"""
Unit/smoke tests for the 3-stage neural manga/manhua pipeline:
RT-DETR-v2 (blocks) + CTD UNet (character mask only) + 2-path / Manga-LaMa (inpainting).
"""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from ml.bubble_rtdetr import BubbleRTDetr
from ml.comic_detector import ComicTextDetector
from ml.cleaning import clean_block_with_mask, clean_page_blocks
from ml.detection import deduplicate_text_detections, sort_detections_reading_order
from ml.manga_pipeline import MangaTranslationPipeline


class NeuralThreeStagePipelineTests(unittest.TestCase):
    def test_multiline_dialogue_in_single_bubble_stays_one_block_and_empty_bubble_ignored(self):
        """
        1. Long multi-line dialogue inside one speech bubble stays as 1 unified block
           (not split into multiple fragments), and empty class-0 `bubble` is not sent to OCR.
        """
        img = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        # Bubble 1 with long multi-line dialogue
        draw.ellipse([40, 40, 260, 260], outline=(0, 0, 0), width=3)
        draw.text((70, 80), "THIS IS A VERY LONG\nMULTI-LINE DIALOGUE\nINSIDE ONE BUBBLE!", fill=(0, 0, 0))
        # Empty bubble 2 (no text_bubble inside)
        draw.ellipse([280, 280, 380, 380], outline=(0, 0, 0), width=2)

        rtdetr_dets = [
            {"box": [40, 40, 260, 260], "score": 0.96, "label": "bubble"},
            {"box": [65, 75, 235, 220], "score": 0.94, "label": "text_bubble"},
            {"box": [280, 280, 380, 380], "score": 0.91, "label": "bubble"},  # empty bubble
        ]
        mock_rtdetr = SimpleNamespace(is_available=True, detect=Mock(return_value=rtdetr_dets))

        # Mock CTD UNet returning mask pixels both inside text_bubble AND spurious artwork noise outside
        import torch
        fake_mask_logits = torch.zeros((1, 1, 1024, 1024), dtype=torch.float32)
        # Put mask inside the text_bubble region and also spurious noise at bottom-left artwork
        fake_mask_logits[0, 0, 200:500, 180:580] = 1.0
        fake_mask_logits[0, 0, 800:900, 20:100] = 1.0
        fake_net = Mock(return_value=(torch.zeros((1, 1, 7)), fake_mask_logits, torch.zeros((1, 2, 1024, 1024))))

        det = ComicTextDetector(device="cpu", half=False)
        with patch("ml.comic_detector.get_shared_bubble_rtdetr", return_value=mock_rtdetr), patch.object(
            det, "load_model", return_value=fake_net
        ):
            blocks, page_mask = det.detect(img)

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["label"], "text_bubble")
        self.assertEqual(blocks[0]["text_box"], [65, 75, 235, 220])
        self.assertEqual(blocks[0]["bubble_box"], [40, 40, 260, 260])
        # Spurious CTD mask outside text_box must be zeroed by intersection
        self.assertEqual(int(page_mask[350, 20]), 0)
        self.assertGreater(int(page_mask[140, 150]), 0)

    def test_textless_page_produces_zero_blocks_and_untouched_image(self):
        """
        2. Textless pages produce 0 text blocks and preserve the original image 100%.
        """
        img = Image.new("RGB", (300, 400), (180, 200, 220))
        ImageDraw.Draw(img).rectangle([40, 40, 260, 360], fill=(90, 120, 160))

        mock_rtdetr = SimpleNamespace(is_available=True, detect=Mock(return_value=[]))
        det = ComicTextDetector(device="cpu", half=False)
        with patch("ml.comic_detector.get_shared_bubble_rtdetr", return_value=mock_rtdetr):
            blocks, page_mask = det.detect(img)

        self.assertEqual(blocks, [])
        self.assertEqual(int(np.sum(page_mask)), 0)

        pipe = MangaTranslationPipeline.__new__(MangaTranslationPipeline)
        pipe.model_lock = threading.RLock()
        pipe.cleaner = None
        pipe.comic_detector = det
        pipe.qwen_engine = Mock()

        with patch("ml.comic_detector.get_shared_bubble_rtdetr", return_value=mock_rtdetr):
            res = pipe.process_page(img, source_lang="auto", target_lang="uz")

        self.assertEqual(res["dialogues"], [])
        self.assertTrue(np.array_equal(np.asarray(res["cleaned_image"]), np.asarray(img)))
        pipe.qwen_engine.ocr_and_translate_crops.assert_not_called()

    def test_colored_gradient_manhua_routes_through_lama_without_rect_artifacts(self):
        """
        3. Colored/gradient manhua crops (`text_free` and colored `text_bubble`) route through
           Manga-LaMa without rectangular patch artifacts, while uniform solid `text_bubble`
           uses fast median fill and unmasked artwork stays 100% untouched.
        """
        h, w = 240, 320
        page_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        # Left half: smooth gradient manhua background (y-gradient red->blue)
        for y in range(h):
            page_rgb[y, :160] = [int(255 * y / h), 80, int(255 * (1 - y / h))]
        # Right half: uniform cream speech bubble [180, 30, 300, 120]
        page_rgb[30:120, 180:300] = [245, 240, 225]

        # Draw text strokes in both regions
        page_mask = np.zeros((h, w), dtype=np.uint8)
        # text_free on gradient artwork
        page_rgb[60:90, 40:120] = [255, 255, 255]
        page_mask[62:88, 42:118] = 255
        # uniform text_bubble
        page_rgb[55:95, 200:280] = [15, 15, 15]
        page_mask[57:93, 202:278] = 255

        blocks = [
            {
                "block_id": "b_1",
                "label": "text_free",
                "category": "free_text",
                "text_box": [38, 58, 122, 92],
                "box": [38, 58, 122, 92],
            },
            {
                "block_id": "b_2",
                "label": "text_bubble",
                "category": "speech_bubble",
                "text_box": [198, 53, 282, 97],
                "box": [180, 30, 300, 120],
                "bubble_box": [180, 30, 300, 120],
            },
        ]

        lama_calls = []

        def _fake_lama(img_pil, mask_pil):
            lama_calls.append((img_pil.size, np.any(np.asarray(mask_pil) > 0)))
            arr = np.asarray(img_pil).copy()
            # Assert aligned to multiple of 8
            self.assertEqual(arr.shape[0] % 8, 0)
            self.assertEqual(arr.shape[1] % 8, 0)
            # Fill masked pixels smoothly from surrounding gradient
            m = np.asarray(mask_pil) > 0
            arr[m] = [120, 80, 135]
            return Image.fromarray(arr)

        cleaned, total_mask = clean_page_blocks(page_rgb, blocks, page_mask, lama=_fake_lama)

        # Only text_free should have called LaMa (uniform solid text_bubble took fast path)
        self.assertEqual(len(lama_calls), 1)
        self.assertEqual(blocks[0]["clean_path"], "manga_lama")
        self.assertEqual(blocks[1]["clean_path"], "fast_solid_fill")
        # Uniform bubble cleaned to cream color
        self.assertTrue(np.allclose(cleaned[75, 240], [245, 240, 225], atol=3))
        # Unmasked artwork far from text boxes is 100% untouched
        self.assertTrue(np.array_equal(cleaned[180:230, 10:150], page_rgb[180:230, 10:150]))

    def test_tall_webtoon_vertical_slicing_and_reading_order(self):
        """
        Tall pages (h/w > 2.0) slice vertically with overlap, map coordinates back,
        and deduplicate across slice seams. Reading order respects RTL vs LTR.
        """
        tall_img = Image.new("RGB", (400, 1800), (255, 255, 255))
        det = BubbleRTDetr(device="cpu", half=False)
        det.model = object()
        det.processor = object()

        slice_calls = []

        def _fake_detect_single(slice_rgb):
            slice_calls.append(slice_rgb.size)
            return [
                {"box": [50, 100, 200, 180], "score": 0.92, "label": "text_bubble"},
            ]

        with patch.object(det, "_detect_single", side_effect=_fake_detect_single):
            out = det.detect(tall_img)

        self.assertGreaterEqual(len(slice_calls), 2)
        self.assertGreaterEqual(len(out), 2)

        # Reading order check: RTL (right first) vs LTR (left first) on same row
        row_blocks = [
            {"box": [20, 20, 120, 80], "text_box": [20, 20, 120, 80], "label": "text_bubble"},
            {"box": [220, 20, 320, 80], "text_box": [220, 20, 320, 80], "label": "text_bubble"},
        ]
        rtl_sorted = sort_detections_reading_order(row_blocks, reading_direction="rtl")
        ltr_sorted = sort_detections_reading_order(row_blocks, reading_direction="ltr")
        self.assertEqual(rtl_sorted[0]["box"][0], 220)
        self.assertEqual(ltr_sorted[0]["box"][0], 20)

        # Class-agnostic deduplication removes overlapping text_bubble & text_free
        dups = [
            {"box": [50, 50, 150, 120], "score": 0.90, "label": "text_bubble"},
            {"box": [52, 52, 148, 118], "score": 0.85, "label": "text_free"},
        ]
        deduped = deduplicate_text_detections(dups)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["label"], "text_bubble")

    def test_tall_webtoon_ctd_unet_slicing_masks_top_and_bottom(self):
        """900x4000 tall webtoon page must slice CTD UNet vertically so both top and bottom regions have mask pixels."""
        import torch
        from ml.comic_detector import ComicTextDetector

        tall_img = Image.new("RGB", (900, 4000), (255, 255, 255))
        draw = ImageDraw.Draw(tall_img)
        draw.rectangle([100, 120, 420, 260], fill=(15, 15, 15))
        draw.rectangle([100, 3600, 420, 3760], fill=(15, 15, 15))

        fake_rtdetr = SimpleNamespace(
            is_available=True,
            detect=lambda _im: [
                {"box": [90, 110, 430, 270], "score": 0.95, "label": "text_bubble"},
                {"box": [90, 3590, 430, 3770], "score": 0.95, "label": "text_bubble"},
            ],
        )

        # Fake CTD UNet returns high mask activation wherever input slice has dark pixels
        def _fake_ctd_net(tensor):
            # tensor shape: [1, 3, H, W], values in [0, 1]
            dark = (tensor.mean(dim=1, keepdim=True) < 0.5).float()
            return None, dark, None

        det = ComicTextDetector(device="cpu", half=False)
        det._net = _fake_ctd_net

        with patch("ml.comic_detector.get_shared_bubble_rtdetr", return_value=fake_rtdetr):
            blocks, mask = det.detect(tall_img)

        self.assertEqual(len(blocks), 2)
        self.assertEqual(mask.shape, (4000, 900))
        self.assertGreater(int(np.count_nonzero(mask[110:270, 90:430])), 100)
        self.assertGreater(int(np.count_nonzero(mask[3590:3770, 90:430])), 100)

    def test_cleaning_recovers_from_single_pixel_noisy_mask(self):
        """A 1-pixel noisy mask inside text_box must fall back to local ink mask so dark text is fully cleaned."""
        from ml.cleaning import clean_block_with_mask

        page = np.full((300, 400, 3), 255, dtype=np.uint8)
        pil_p = Image.fromarray(page)
        draw = ImageDraw.Draw(pil_p)
        draw.rectangle([40, 40, 300, 160], outline=(0, 0, 0), width=3)
        # Draw thin text-like dark strokes inside the white bubble
        for x_bar in range(95, 235, 18):
            draw.rectangle([x_bar, 82, x_bar + 4, 114], fill=(10, 10, 10))
        page_rgb = np.array(pil_p)

        noisy_mask = np.zeros((300, 400), dtype=np.uint8)
        noisy_mask[82, 95] = 255  # Only 1 noisy pixel

        block = {
            "box": [40, 40, 300, 160],
            "text_box": [80, 70, 250, 125],
            "bubble_box": [45, 45, 295, 155],
            "label": "text_bubble",
            "category": "speech_bubble",
        }
        cleaned, applied, path_used = clean_block_with_mask(page_rgb, block, noisy_mask, lama=None)
        self.assertEqual(path_used, "fast_solid_fill")
        self.assertGreater(int(np.count_nonzero(applied)), 500)
        self.assertGreater(int(np.min(cleaned[80:116, 90:245])), 240)

    def test_typesetting_scales_font_above_24px_in_large_bubbles(self):
        """Large high-DPI speech bubbles should use font sizes > 24px when text fits comfortably."""
        from ml.typesetting import render_translated_dialogues
        from PIL import ImageFont

        captured_sizes = []
        import ml.typesetting as ts_mod
        orig_get_styled_font = ts_mod.get_styled_font

        def _spy_font(style, size, sample_text=""):
            captured_sizes.append(size)
            return orig_get_styled_font(style, size, sample_text=sample_text)

        big_img = Image.new("RGB", (900, 900), (255, 255, 255))
        dlgs = [{
            "bbox": [100, 100, 600, 500],
            "translation": "SALOM!",
            "category": "speech_bubble",
        }]
        with patch.object(ts_mod, "get_styled_font", side_effect=_spy_font):
            _ = render_translated_dialogues(big_img, dlgs)

        self.assertTrue(any(s > 24 for s in captured_sizes), f"Expected font size > 24, got {captured_sizes}")

    def test_pdf_renderer_cyrillic_searchable_and_no_empty_page_transcript(self):
        """Cyrillic search layer must preserve Cyrillic without '?', and empty comic pages must not append A4 pages."""
        import tempfile
        from pathlib import Path
        import pymupdf
        import pdf_renderer
        import routes_pdf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_pdf = root / "comic.pdf"
            out_pdf = root / "comic_out.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page(width=400, height=600)
            p1.draw_rect(pymupdf.Rect(30, 40, 220, 140), fill=(1, 1, 1), color=(0, 0, 0))
            p2 = doc.new_page(width=400, height=600)
            p2.draw_rect(pymupdf.Rect(0, 0, 400, 600), fill=(0.95, 0.95, 0.95))
            doc.save(src_pdf)
            doc.close()

            cleaned_p1 = Image.new("RGB", (400, 600), (255, 255, 255))
            cleaned_p1.save(root / "cleaned_page_0000.png")

            # Verify routes_pdf returns empty_comic_page cleanly without error when no blocks detected
            fake_pipe = SimpleNamespace(
                process_page=lambda _im, **_kw: {
                    "cleaned_image": Image.new("RGB", (400, 600), "white"),
                    "cleaned_bubble_ids": [],
                    "requires_ocr_fallback": False,
                    "detected_source_lang": "en",
                    "dialogues": [],
                }
            )
            with pymupdf.open(src_pdf) as src_doc, patch("main.get_manga_pipeline", return_value=fake_pipe):
                empty_res = routes_pdf.ocr_pdf_page(src_doc[1], "en", "comic", page_index=1, job_dir=root)
            self.assertEqual(empty_res["blocks"], [])
            self.assertFalse(empty_res.get("ocr_attempted", True))
            self.assertTrue(empty_res.get("empty_comic_page"))

            pages_data = [
                {
                    "cleaned_image_filename": "cleaned_page_0000.png",
                    "ocr_attempted": True,
                    "blocks": [
                        {
                            "original": "WHY DID I...",
                            "translated": "ПОЧЕМУ Я...",
                            "bbox": [30, 40, 220, 140],
                            "overlay_bbox": [30, 40, 220, 140],
                            "category": "speech_bubble",
                            "cleaned": True,
                        }
                    ],
                },
                {
                    "cleaned_image_filename": None,
                    "ocr_attempted": False,
                    "empty_comic_page": True,
                    "blocks": [],
                },
            ]
            pdf_renderer._write_comic_pdf(src_pdf, out_pdf, pages_data, include_source=False)

            with pymupdf.open(out_pdf) as out_doc:
                self.assertEqual(out_doc.page_count, 2)
                p1_text = out_doc[0].get_text()
                self.assertIn("ПОЧЕМУ", p1_text)
                self.assertNotIn("?", p1_text)

    def test_uniform_ring_ignores_missed_ink_outliers_and_uses_outer_margin(self):
        """Missed dark strokes adjacent to mask must not break _is_uniform_ring uniformity."""
        from ml.cleaning import _is_uniform_ring

        crop = np.full((160, 200, 3), 248, dtype=np.uint8)
        mask = np.zeros((160, 200), dtype=np.uint8)
        mask[55:105, 55:145] = 255
        # Place missed dark ink pixels right in the 9px ring outside mask
        crop[50:54, 70:110] = [10, 10, 10]

        is_uni, med = _is_uniform_ring(
            crop,
            mask,
            ring_bounds=(15, 15, 185, 145),
            text_box_bounds=(45, 45, 155, 115),
        )
        self.assertTrue(is_uni)
        self.assertIsNotNone(med)
        self.assertTrue(np.allclose(med, [248, 248, 248], atol=2))

    def test_lama_aligned_crop_downscales_oversized_crop_before_lama(self):
        """Crops with max side > 1024 must downscale to <=1024 before LaMa and restore exact shape."""
        from ml.cleaning import _run_lama_aligned_crop

        crop_rgb = np.full((640, 1280, 3), 200, dtype=np.uint8)
        crop_mask = np.zeros((640, 1280), dtype=np.uint8)
        crop_mask[200:400, 400:800] = 255
        seen_sizes = []

        def _fake_lama(im, _m):
            seen_sizes.append(im.size)
            return im

        out = _run_lama_aligned_crop(crop_rgb, crop_mask, _fake_lama)
        self.assertEqual(out.shape, (640, 1280, 3))
        self.assertEqual(len(seen_sizes), 1)
        self.assertLessEqual(max(seen_sizes[0]), 1024)

    def test_comic_pdf_jobs_use_single_worker_and_routes_clamps_native_scale(self):
        """Comic PDF mode caps page_workers=1 by default and clamps OCR render scale to native image scale."""
        import os
        import tempfile
        from pathlib import Path
        import pymupdf
        import routes_pdf
        import pdf_jobs
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_pdf = root / "webtoon_native.pdf"
            img_path = root / "panel.png"
            Image.new("RGB", (900, 1200), (255, 255, 255)).save(img_path)
            doc = pymupdf.open()
            p = doc.new_page(width=900, height=1200)
            p.insert_image(p.rect, filename=str(img_path))
            doc.save(src_pdf)
            doc.close()

            captured_sizes = []

            def _fake_process_page(pil_im, **_kw):
                captured_sizes.append(pil_im.size)
                return {
                    "cleaned_image": pil_im.copy(),
                    "cleaned_bubble_ids": [],
                    "requires_ocr_fallback": False,
                    "detected_source_lang": "en",
                    "dialogues": [],
                }

            fake_pipe = SimpleNamespace(process_page=_fake_process_page)
            with pymupdf.open(src_pdf) as src_doc, patch("main.get_manga_pipeline", return_value=fake_pipe):
                routes_pdf.ocr_pdf_page(src_doc[0], "en", "comic", page_index=0, job_dir=root)
            self.assertEqual(captured_sizes, [(900, 1200)])

            # Verify comic mode defaults to 1 worker even when MANGA_PDF_PAGE_WORKERS=4
            seen_threads = set()

            def _fake_ocr(_pg, _sl, _dm, **_kw):
                seen_threads.add(threading.get_ident())
                return {"blocks": [], "detected_source_lang": "en", "ocr_attempted": False}

            # Create 2-page PDF
            doc2 = pymupdf.open()
            for _ in range(2):
                p_i = doc2.new_page(width=200, height=200)
                p_i.insert_image(p_i.rect, filename=str(img_path))
            src2 = root / "two_comic.pdf"
            doc2.save(src2)
            doc2.close()

            with patch.dict(os.environ, {"MANGA_PDF_PAGE_WORKERS": "4"}, clear=False):
                pdf_jobs.translate_pdf_file(
                    input_path=src2,
                    output_path=root / "two_out.pdf",
                    page_cache_path=root / "cache.json",
                    title="T",
                    source_lang="en",
                    target_lang="ru",
                    output_mode="translated",
                    translate_text=lambda t, tl, sl: t,
                    progress_callback=lambda *_: None,
                    cancel_event=threading.Event(),
                    ocr_page=_fake_ocr,
                    document_mode="comic",
                )
            self.assertEqual(len(seen_threads), 1)

    def test_comic_pdf_fallback_avoids_xobject_duplication_and_compresses_jpeg(self):
        """Fallback branch must rasterize only the target page as JPEG without cloning source PDF XObjects."""
        import tempfile
        from pathlib import Path
        import pymupdf
        import pdf_renderer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_pdf = root / "multi_noisy.pdf"
            out_pdf = root / "single_out.pdf"
            doc = pymupdf.open()
            rng = np.random.default_rng(42)
            for idx in range(3):
                arr = rng.integers(0, 255, size=(500, 500, 3), dtype=np.uint8)
                im_path = root / f"noise_{idx}.png"
                Image.fromarray(arr).save(im_path)
                pg = doc.new_page(width=500, height=500)
                pg.insert_image(pg.rect, filename=str(im_path))
            doc.save(src_pdf)
            doc.close()

            # Render only page 0 via fallback (cleaned_image_filename=None)
            pages_data = [{
                "cleaned_image_filename": None,
                "ocr_attempted": False,
                "blocks": [],
            }]
            pdf_renderer._write_comic_pdf(src_pdf, out_pdf, pages_data, include_source=False)

            with pymupdf.open(out_pdf) as out_doc:
                self.assertEqual(out_doc.page_count, 1)
                self.assertEqual(len(out_doc[0].get_images(full=True)), 1)
            self.assertLess(out_pdf.stat().st_size, src_pdf.stat().st_size * 0.5)

    def test_get_image_info_ignores_shared_xobjects_from_other_pages(self):
        """_compute_page_native_scale uses get_image_info(xrefs=True) so shared /Resources from other pages are ignored."""
        import tempfile
        from pathlib import Path
        import pymupdf
        import pdf_renderer
        import routes_pdf

        self.assertGreaterEqual(routes_pdf.PDF_OCR_MAX_PIXELS, 24 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            big_im = root / "big.png"
            small_im = root / "small.png"
            Image.new("RGB", (900, 3000), (255, 255, 255)).save(big_im)
            Image.new("RGB", (450, 400), (255, 255, 255)).save(small_im)

            pdf_path = root / "shared_res.pdf"
            doc = pymupdf.open()
            doc.new_page(width=900, height=3000)
            doc.new_page(width=450, height=400)
            doc[0].insert_image(doc[0].rect, filename=str(big_im))
            doc[1].insert_image(doc[1].rect, filename=str(small_im))
            # Share page 0's image inside page 1's /Resources/XObject while page 1 only draws small_im
            p1_res = doc.xref_get_key(doc[1].xref, "Resources")
            big_img_xref = doc[0].get_images(full=True)[0][0]
            if p1_res[0] == "xref":
                res_xref = int(p1_res[1].split()[0])
                doc.xref_set_key(res_xref, "XObject/UnusedBig", f"{big_img_xref} 0 R")
            else:
                doc.xref_set_key(doc[1].xref, "Resources/XObject/UnusedBig", f"{big_img_xref} 0 R")
            doc.save(pdf_path)
            doc.close()

            with pymupdf.open(pdf_path) as check_doc:
                # get_images(full=True) on page 1 sees UnusedBig (900x3000 -> scale 7.5),
                # whereas _compute_page_native_scale (get_image_info) sees only placed 450x400 -> 1.0
                self.assertEqual(len(check_doc[1].get_images(full=True)), 2)
                self.assertAlmostEqual(pdf_renderer._compute_page_native_scale(check_doc[1]), 1.0, places=2)

    def test_small_comic_block_never_creates_false_overflow_page(self):
        """A small block already rendered on composited_img must not append a spurious A4 overflow page."""
        import tempfile
        from pathlib import Path
        import pymupdf
        import pdf_renderer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_pdf = root / "small_block.pdf"
            out_pdf = root / "small_block_out.pdf"
            doc = pymupdf.open()
            doc.new_page(width=400, height=600)
            doc.save(src_pdf)
            doc.close()

            Image.new("RGB", (400, 600), (255, 255, 255)).save(root / "cleaned_p0.png")
            pages_data = [
                {
                    "cleaned_image_filename": "cleaned_p0.png",
                    "ocr_attempted": True,
                    "blocks": [
                        {
                            "original": "RD | DE TE",
                            "translated": "RD | DETE",
                            "bbox": [20, 20, 42, 32],
                            "overlay_bbox": [20, 20, 42, 32],
                            "category": "speech_bubble",
                            "cleaned": False,
                        },
                        {
                            "original": "Tiny box",
                            "translated": "Kichik matn sig'sa ham sig'masa ham A4 chiqmasin",
                            "bbox": [50, 50, 72, 62],
                            "overlay_bbox": [50, 50, 72, 62],
                            "category": "speech_bubble",
                            "cleaned": True,
                        },
                    ],
                }
            ]
            pdf_renderer._write_comic_pdf(src_pdf, out_pdf, pages_data, include_source=False)
            with pymupdf.open(out_pdf) as out_doc:
                self.assertEqual(out_doc.page_count, 1)

    def test_qwen_crop_uses_320_max_tokens_and_prompt_rules(self):
        """ocr_and_translate_crop/crops must use max_new_tokens=320 and include brevity + term consistency rules."""
        from ml.qwen_vl_engine import QwenVLEngine, _build_ocr_translate_prompt

        prompt = _build_ocr_translate_prompt(target_lang="ru", source_lang="en")
        self.assertIn("concise", prompt.lower())
        self.assertIn("consistent", prompt.lower())

        eng = QwenVLEngine()
        captured_tokens = []

        def _fake_gen(crops, _prompt, max_new_tokens=160):
            captured_tokens.append(max_new_tokens)
            return ['{"src": "S-Rank", "tgt": "S-Ранг"}' for _ in crops]

        crop = Image.new("RGB", (80, 60), (255, 255, 255))
        with patch.object(eng, "load_model", return_value=(object(), object())), patch.object(
            eng, "_generate_batch", side_effect=_fake_gen
        ):
            src, tgt = eng.ocr_and_translate_crop(crop, "ru", "en")
            self.assertEqual((src, tgt), ("S-Rank", "S-Ранг"))
            batch = eng.ocr_and_translate_crops([crop, crop], "ru", "en", batch_size=2)
            self.assertEqual(len(batch), 2)
        self.assertEqual(captured_tokens, [320, 320])

    def test_font_style_prefers_static_bold_with_cyrillic_and_uzbek(self):
        """Static bold fonts must take priority over variable fonts while preserving Cyrillic + Uzbek glyphs."""
        from pathlib import Path
        from ml.font_style import get_styled_font, verify_font_glyph_coverage

        sample = "Привет мир! O'zbekcha ÖöĞğŞşÇç"
        for style, expected_names in (
            ("dialogue", {"BalsamiqSans-Bold.ttf", "comicbd.ttf"}),
            ("shout", {"RussoOne-Regular.ttf", "BalsamiqSans-Bold.ttf"}),
            ("narration", {"PTSerif-Bold.ttf", "BalsamiqSans-Bold.ttf"}),
            ("thought", {"BalsamiqSans-BoldItalic.ttf", "BalsamiqSans-Italic.ttf"}),
            ("sfx_title", {"AmaticSC-Bold.ttf", "RussoOne-Regular.ttf"}),
        ):
            f = get_styled_font(style, 22, sample_text=sample)
            self.assertIn(Path(f.path).name, expected_names)
            self.assertTrue(verify_font_glyph_coverage(f, "АаЯяÖöĞğŞşÇç"))


if __name__ == "__main__":
    unittest.main()
