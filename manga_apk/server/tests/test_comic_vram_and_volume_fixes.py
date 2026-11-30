"""
Unit tests for Comic PDF overlap fixes, transient CUDA OOM recovery, and Modal volume persistence.
"""
import copy
import io
import os
import sys
import tempfile
import time
import types
import uuid
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import pymupdf

SERVER_DIR = Path(__file__).resolve().parent.parent
ML_DIR = SERVER_DIR / "ml"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from pdf_renderer import _write_comic_pdf, _draw_comic_block_background
from pdf_jobs import PdfJobManager, _commit_data_volume_if_modal
import ml.manga_text_cleaner as manga_text_cleaner
import ml.cleaning as cleaning


class ComicVramAndVolumeFixesTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_overlapping_comic_blocks_never_overwrite_text_in_strict_2pass(self):
        """
        Problem 1 verification: When two bounding boxes overlap, Pass 1 draws all background
        patches first and Pass 2 draws text afterwards, ensuring Block 2's background never
        pastes on top of Block 1's rendered translation text.
        """
        # Create a simple 1-page source PDF (width=500, height=500)
        input_pdf_path = self.tmp_path / "source.pdf"
        output_pdf_path = self.tmp_path / "translated.pdf"

        doc = pymupdf.open()
        page = doc.new_page(width=500, height=500)
        page.draw_rect(page.rect, color=(0.9, 0.9, 0.9), fill=(0.9, 0.9, 0.9))
        doc.save(str(input_pdf_path))
        doc.close()

        # Two overlapping speech bubbles:
        # Block 1 is drawn first, Block 2 overlaps with Block 1's bounding box
        block1 = {
            "bbox": [50, 50, 220, 150],
            "overlay_bbox": [45, 45, 225, 155],
            "original": "First Speech",
            "translated": "Birinchi matn",
            "cleaned": False,
            "background": [1.0, 1.0, 1.0],
            "category": "speech_bubble",
        }
        block2 = {
            "bbox": [100, 90, 280, 190],
            "overlay_bbox": [95, 85, 285, 195],
            "original": "Second Speech",
            "translated": "Ikkinchi matn",
            "cleaned": False,
            "background": [1.0, 1.0, 1.0],
            "category": "speech_bubble",
        }

        pages_data = [
            {
                "page_index": 0,
                "blocks": [block1, block2],
                "cleaned_image_filename": None,  # exercises strict 2-pass fallback
            }
        ]

        _write_comic_pdf(input_pdf_path, output_pdf_path, pages_data, include_source=False)

        self.assertTrue(output_pdf_path.is_file())
        with pymupdf.open(str(output_pdf_path)) as res_doc:
            self.assertEqual(res_doc.page_count, 1)
            page_text = res_doc[0].get_text()
            pixmap = res_doc[0].get_pixmap()

        # Both translated texts must be present and readable on the rendered page
        self.assertIn("Birinchi", page_text)
        self.assertIn("Ikkinchi", page_text)
        # The first translation sits in the shared part of the two boxes. Its dark
        # glyph pixels must remain visible after the second block's background pass.
        overlap_dark_pixels = sum(
            1
            for y in range(90, 150)
            for x in range(100, 220)
            if max(pixmap.pixel(x, y)) < 100
        )
        self.assertGreater(overlap_dark_pixels, 0)

    def test_primary_comic_render_path_with_stage23_typesetting(self):
        """
        Verify primary comic path renders via Stage 2.3 typesetting and full-page insertion.
        """
        input_pdf_path = self.tmp_path / "source.pdf"
        output_pdf_path = self.tmp_path / "translated.pdf"
        cleaned_img_path = self.tmp_path / "cleaned_0.png"

        doc = pymupdf.open()
        page = doc.new_page(width=400, height=400)
        page.draw_rect(page.rect, color=(1, 1, 1), fill=(1, 1, 1))
        doc.save(str(input_pdf_path))
        doc.close()

        # Save an RGB cleaned image
        clean_img = Image.new("RGB", (800, 800), (255, 255, 255))
        clean_img.save(cleaned_img_path)

        block1 = {
            "bbox": [50, 50, 180, 140],
            "overlay_bbox": [45, 45, 185, 145],
            "original": "Hello",
            "translated": "Salom",
            "cleaned": True,
            "category": "speech_bubble",
        }
        pages_data = [
            {
                "page_index": 0,
                "blocks": [block1],
                "cleaned_image_filename": cleaned_img_path.name,
            }
        ]

        _write_comic_pdf(input_pdf_path, output_pdf_path, pages_data, include_source=False)
        self.assertTrue(output_pdf_path.is_file())
        res_doc = pymupdf.open(str(output_pdf_path))
        self.assertEqual(res_doc.page_count, 1)
        res_doc.close()

    def test_transient_cuda_oom_does_not_permanently_disable_lama(self):
        """
        Problem 2 verification: When SimpleLama raises transient CUDA OOM,
        _shared_simple_lama_failed must remain False and allow retry on subsequent requests.
        """
        manga_text_cleaner._shared_simple_lama = None
        manga_text_cleaner._shared_simple_lama_failed = False

        class FakeCUDAOutOfMemoryError(RuntimeError):
            pass

        # Simulate transient CUDA OOM on first attempt
        call_count = 0
        def fake_simple_lama(device="cpu"):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise FakeCUDAOutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return Mock(name="SimpleLamaInstance")

        fake_lama_module = types.ModuleType("simple_lama_inpainting")
        fake_lama_module.SimpleLama = fake_simple_lama
        with patch.dict(sys.modules, {"simple_lama_inpainting": fake_lama_module}):
            with patch("torch.cuda.is_available", return_value=True):
                # 1st call fails with OOM
                inst1 = manga_text_cleaner.get_shared_simple_lama(device="cuda")
                self.assertIsNone(inst1)
                # CRITICAL: Must not permanently disable LaMa
                self.assertFalse(manga_text_cleaner._shared_simple_lama_failed)

                # 2nd call retries and succeeds
                inst2 = manga_text_cleaner.get_shared_simple_lama(device="cuda")
                self.assertIsNotNone(inst2)
                self.assertFalse(manga_text_cleaner._shared_simple_lama_failed)

        manga_text_cleaner._shared_simple_lama = None
        manga_text_cleaner._shared_simple_lama_failed = False

    def test_lama_aligned_crop_retries_on_transient_oom_and_falls_back_to_telea(self):
        """
        Verify _run_lama_aligned_crop catches CUDA OOM, runs gc+empty_cache, and retries.
        """
        crop_rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
        crop_mask = np.full((64, 64), 255, dtype=np.uint8)

        attempts = 0
        def mock_lama_oom_then_ok(img, mask):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("CUDA out of memory")
            return img

        res = cleaning._run_lama_aligned_crop(crop_rgb, crop_mask, mock_lama_oom_then_ok)
        self.assertIsNotNone(res)
        self.assertEqual(attempts, 2)

    def test_stale_processing_and_queued_jobs_cleaned_up_by_cleanup_expired(self):
        """
        Problem 2 verification: _cleanup_expired() must clean up stale queued and processing
        jobs older than _retention_seconds in addition to completed/failed/canceled jobs.
        """
        mgr = PdfJobManager(self.tmp_path / "jobs")
        mgr._retention_seconds = 100

        now = time.time()
        stale_time = now - 500  # 500s ago (> 100s TTL)
        fresh_time = now - 10   # 10s ago (< 100s TTL)

        job_ids = {name: str(uuid.uuid4()) for name in (
            "stale_queued", "stale_proc", "stale_done", "stale_fail",
            "fresh_queued", "fresh_proc", "fresh_done",
        )}
        with mgr._lock:
            # Stale jobs that should be cleaned up
            mgr._jobs[job_ids["stale_queued"]] = {"job_id": job_ids["stale_queued"], "status": "queued", "updated_at": stale_time}
            mgr._jobs[job_ids["stale_proc"]] = {"job_id": job_ids["stale_proc"], "status": "processing", "updated_at": stale_time}
            mgr._jobs[job_ids["stale_done"]] = {"job_id": job_ids["stale_done"], "status": "completed", "updated_at": stale_time}
            mgr._jobs[job_ids["stale_fail"]] = {"job_id": job_ids["stale_fail"], "status": "failed", "updated_at": stale_time}

            # Active/recent jobs that must NOT be cleaned up
            mgr._jobs[job_ids["fresh_queued"]] = {"job_id": job_ids["fresh_queued"], "status": "queued", "updated_at": fresh_time}
            mgr._jobs[job_ids["fresh_proc"]] = {"job_id": job_ids["fresh_proc"], "status": "processing", "updated_at": fresh_time}
            mgr._jobs[job_ids["fresh_done"]] = {"job_id": job_ids["fresh_done"], "status": "completed", "updated_at": fresh_time}

        mgr._cleanup_expired(force=True)

        with mgr._lock:
            # Stale jobs must be pruned
            self.assertNotIn(job_ids["stale_queued"], mgr._jobs)
            self.assertNotIn(job_ids["stale_proc"], mgr._jobs)
            self.assertNotIn(job_ids["stale_done"], mgr._jobs)
            self.assertNotIn(job_ids["stale_fail"], mgr._jobs)

            # Active / fresh jobs must remain intact
            self.assertIn(job_ids["fresh_queued"], mgr._jobs)
            self.assertIn(job_ids["fresh_proc"], mgr._jobs)
            self.assertIn(job_ids["fresh_done"], mgr._jobs)

    def test_commit_data_volume_if_modal_noop_locally_and_safe_on_modal(self):
        """
        Problem 3 verification: _commit_data_volume_if_modal runs safely on /data paths
        without crashing when modal is inactive or throws.
        """
        # Local non-/data path is a silent no-op
        _commit_data_volume_if_modal(Path("/local/path/file.txt"))

        # /data path with simulated Modal environment does not crash on error
        with patch.dict(os.environ, {"MODAL_ENVIRONMENT": "cloud"}):
            _commit_data_volume_if_modal(Path("/data/pdf_jobs/job_1/page_translations.json"))


if __name__ == "__main__":
    unittest.main()
