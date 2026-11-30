"""
Neural detection post-processing: light class-agnostic NMS / containment deduplication,
bubble-to-text metadata matching, and reading-order sorting (RTL manga / LTR manhua).
"""
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

try:
    from geometry import _has_continuous_dark_segment
except (ImportError, ValueError):
    from .geometry import _has_continuous_dark_segment


def _crop_reading_key(r, reading_direction: str = "rtl", col_map: dict = None, line_idx_map: dict = None, coord_scale: float = 2.0):
    """
    Sort key function for OCR items inside a crop, supporting RTL manga reading direction
    and multi-column/line grouping.
    """
    col = col_map.get(id(r), 0) if col_map else 0
    line_idx = line_idx_map.get(id(r), None) if line_idx_map else None
    div = coord_scale if coord_scale and coord_scale > 0 else 1.0

    if isinstance(r, dict) and "box" in r:
        box = r["box"]
        y_c = (box[1] + box[3]) / 2.0
        x1 = box[0]
        x_c = (box[0] + box[2]) / 2.0
    elif isinstance(r, (list, tuple)) and len(r) > 0 and isinstance(r[0], (list, tuple)):
        ys = [pt[1] / div if isinstance(pt, (list, tuple)) else pt for pt in r[0]]
        xs = [pt[0] / div if isinstance(pt, (list, tuple)) else pt for pt in r[0]]
        y_c = (min(ys) + max(ys)) / 2.0
        x1 = min(xs)
        x_c = (min(xs) + max(xs)) / 2.0
    elif isinstance(r, (list, tuple)) and len(r) >= 4 and not isinstance(r[0], (list, tuple)):
        y_c = (r[1] + r[3]) / 2.0
        x1 = r[0]
        x_c = (r[0] + r[2]) / 2.0
    else:
        y_c = 0.0
        x1 = 0.0
        x_c = 0.0

    if col_map is not None or line_idx_map is not None:
        y_val = line_idx if line_idx is not None else y_c
        return (col, y_val, x1)

    if reading_direction == "rtl":
        return (y_c, -x_c)
    return (y_c, x1)


def _box_iou_and_contain(box_a: List[int], box_b: List[int]) -> tuple[float, float]:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])))
    area_b = float(max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])))
    iou = inter / max(1.0, area_a + area_b - inter)
    contain = inter / min(area_a, area_b)
    return iou, contain


def deduplicate_text_detections(
    detections: List[Dict[str, Any]],
    iou_thresh: float = 0.50,
    contain_thresh: float = 0.75,
) -> List[Dict[str, Any]]:
    """
    Light class-agnostic NMS / containment deduplication across text_bubble and text_free
    so duplicate overlapping boxes are not emitted, without any pixel-distance splitting.
    """
    if not detections or len(detections) <= 1:
        return list(detections) if detections else []

    def _priority(det: Dict[str, Any]) -> tuple[float, float]:
        score = float(det.get("score", det.get("confidence", 0.5)))
        label = det.get("label", "")
        bonus = 0.05 if label == "text_bubble" else 0.0
        b = det.get("text_box") or det.get("box") or [0, 0, 0, 0]
        area = float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))
        return (score + bonus, area)

    ordered = sorted(detections, key=_priority, reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        cb = cand.get("text_box") or cand.get("box") or [0, 0, 0, 0]
        is_dup = False
        for prev in kept:
            pb = prev.get("text_box") or prev.get("box") or [0, 0, 0, 0]
            iou, contain = _box_iou_and_contain(cb, pb)
            if iou >= iou_thresh or contain >= contain_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


def match_bubbles_to_text_blocks(
    text_detections: List[Dict[str, Any]],
    bubble_detections: List[Dict[str, Any]],
    min_contain: float = 0.50,
) -> List[Dict[str, Any]]:
    """
    Matches RT-DETR-v2 class-0 `bubble` bounds to `text_bubble` detections as layout
    metadata (`bubble_box`). Empty bubbles without text are never emitted.
    """
    if not text_detections:
        return []
    bubbles = [b["box"] for b in (bubble_detections or []) if b.get("box")]
    if not bubbles:
        return [dict(d) for d in text_detections]

    # Count how many text blocks fall into each bubble so shared multi-text bubbles
    # keep tight text_box as bbox while still preserving bubble_box metadata.
    assigned_bubble_idx: List[Optional[int]] = []
    bubble_hit_counts: Dict[int, int] = {}

    for det in text_detections:
        if det.get("label") != "text_bubble":
            assigned_bubble_idx.append(None)
            continue
        tb = det["box"]
        tb_area = float(max(1, (tb[2] - tb[0]) * (tb[3] - tb[1])))
        best_idx = None
        best_area = float("inf")
        for b_idx, bb in enumerate(bubbles):
            ix1, iy1 = max(tb[0], bb[0]), max(tb[1], bb[1])
            ix2, iy2 = min(tb[2], bb[2]), min(tb[3], bb[3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = float((ix2 - ix1) * (iy2 - iy1))
            if inter / tb_area >= min_contain:
                b_area = float(max(1, (bb[2] - bb[0]) * (bb[3] - bb[1])))
                if b_area < best_area:
                    best_area = b_area
                    best_idx = b_idx
        assigned_bubble_idx.append(best_idx)
        if best_idx is not None:
            bubble_hit_counts[best_idx] = bubble_hit_counts.get(best_idx, 0) + 1

    enriched: List[Dict[str, Any]] = []
    for det, b_idx in zip(text_detections, assigned_bubble_idx):
        out = dict(det)
        if b_idx is not None:
            out["bubble_box"] = list(bubbles[b_idx])
            if bubble_hit_counts.get(b_idx, 0) == 1:
                out["layout_box"] = list(bubbles[b_idx])
        enriched.append(out)
    return enriched


def sort_detections_reading_order(
    detections: List[Dict[str, Any]],
    reading_direction: str = "rtl",
) -> List[Dict[str, Any]]:
    """
    Sort detected text blocks in reading order:
    - 'rtl' (manga): top-to-bottom bands, right-to-left within a band.
    - 'ltr' (manhua/webtoon): top-to-bottom bands, left-to-right within a band.
    """
    if not detections or len(detections) <= 1:
        return list(detections) if detections else []

    direction = (reading_direction or "rtl").strip().lower()
    is_rtl = (direction == "rtl")

    def _coords(det: Dict[str, Any]) -> tuple[float, float, float, float]:
        b = det.get("text_box") or det.get("box") or det.get("bbox") or [0, 0, 0, 0]
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])

    # Sort primarily by vertical top/center into row bands, then horizontally by direction
    heights = [max(1.0, _coords(d)[3] - _coords(d)[1]) for d in detections]
    med_h = sorted(heights)[len(heights) // 2]
    band_tol = max(24.0, med_h * 0.65)

    # First sort top-to-bottom by y_center
    by_y = sorted(detections, key=lambda d: 0.5 * (_coords(d)[1] + _coords(d)[3]))
    bands: List[List[Dict[str, Any]]] = []
    for det in by_y:
        _, y1, _, y2 = _coords(det)
        yc = 0.5 * (y1 + y2)
        placed = False
        for band in bands:
            band_y = sum(0.5 * (_coords(x)[1] + _coords(x)[3]) for x in band) / len(band)
            if abs(yc - band_y) <= band_tol:
                band.append(det)
                placed = True
                break
        if not placed:
            bands.append([det])

    ordered: List[Dict[str, Any]] = []
    for band in bands:
        band.sort(
            key=lambda d: -(0.5 * (_coords(d)[0] + _coords(d)[2])) if is_rtl else (0.5 * (_coords(d)[0] + _coords(d)[2]))
        )
        ordered.extend(band)
    return ordered


def detect_stepped_box_split_y(gray, cluster_box):
    """
    Symmetric vertical stepped-box detector (upper box + lower offset box).
    Extracts the main white connected component in gray > 200 within cluster_box.
    If fill_ratio < 0.80 and at least one corner (15%x15% zone) is empty,
    checks for a sharp horizontal step in x_left(y) or x_right(y) where
    abs(diff) >= max(15, int(0.15 * bw)).
    Returns absolute image coordinate y_split = y1 + step_y, or None.
    """
    if gray is None or gray.size == 0 or cluster_box is None:
        return None

    if isinstance(cluster_box, dict):
        cluster_box = cluster_box.get("box", cluster_box.get("text_box", cluster_box))
    if not isinstance(cluster_box, (list, tuple)) or len(cluster_box) < 4:
        return None

    gh, gw = gray.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in cluster_box[:4]]
    x1 = max(0, min(gw, x1))
    x2 = max(0, min(gw, x2))
    y1 = max(0, min(gh, y1))
    y2 = max(0, min(gh, y2))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 10 or bh <= 10:
        return None

    patch = gray[y1:y2, x1:x2]
    white_mask = (patch > 200).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
    if num_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_label = 1 + int(np.argmax(areas))
    main_white_comp = (labels == max_label)
    white_area = int(stats[max_label, cv2.CC_STAT_AREA])
    fill_ratio = white_area / float(bw * bh)

    if fill_ratio >= 0.80:
        return None

    cw = max(1, int(0.15 * bw))
    ch = max(1, int(0.15 * bh))
    tl = main_white_comp[0:ch, 0:cw]
    tr = main_white_comp[0:ch, bw - cw:bw]
    bl = main_white_comp[bh - ch:bh, 0:cw]
    br = main_white_comp[bh - ch:bh, bw - cw:bw]
    corner_means = [float(np.mean(tl)), float(np.mean(tr)), float(np.mean(bl)), float(np.mean(br))]
    if not any(m < 0.30 for m in corner_means):
        return None

    x_left = np.zeros(bh, dtype=np.int32)
    x_right = np.zeros(bh, dtype=np.int32)
    valid = np.zeros(bh, dtype=bool)
    for y in range(bh):
        cols = np.where(main_white_comp[y, :])[0]
        if len(cols) > 0:
            x_left[y] = cols[0]
            x_right[y] = cols[-1]
            valid[y] = True

    if not np.any(valid):
        return None

    valid_indices = np.where(valid)[0]
    for y in range(bh):
        if not valid[y]:
            nearest = valid_indices[np.argmin(np.abs(valid_indices - y))]
            x_left[y] = x_left[nearest]
            x_right[y] = x_right[nearest]

    min_jump = max(15, int(0.15 * bw))
    y_start = max(1, int(0.10 * bh))
    y_end = min(bh - 1, int(0.90 * bh))

    step_left = None
    max_d_left = 0
    for y in range(y_start, y_end):
        for k in (1, 2, 3):
            if y + k < bh:
                d = abs(int(x_left[y + k]) - int(x_left[y]))
                if d >= min_jump and d > max_d_left:
                    max_d_left = d
                    step_left = y + (k + 1) // 2

    step_right = None
    max_d_right = 0
    for y in range(y_start, y_end):
        for k in (1, 2, 3):
            if y + k < bh:
                d = abs(int(x_right[y + k]) - int(x_right[y]))
                if d >= min_jump and d > max_d_right:
                    max_d_right = d
                    step_right = y + (k + 1) // 2

    if step_left is not None and step_right is not None:
        step_y = int(round((step_left + step_right) / 2.0))
    elif step_left is not None:
        step_y = step_left
    elif step_right is not None:
        step_y = step_right
    else:
        return None

    return y1 + step_y


def split_joined_bubble_lobes(gray: np.ndarray, bubble_box, mask_u8=None):
    """
    Universal geometry-based bubble-lobe splitter using Distance Transform + Watershed.
    Handles horizontal, vertical, and diagonal figure-8 / joined double-bubbles while
    preserving single oval/elongated bubbles via a mandatory saddle-depth guard.
    Returns a list of (lobe_mask_bool_in_patch, [lx1, ly1, lx2, ly2]) or [] if < 2 lobes.
    """
    if gray is None or gray.size == 0 or bubble_box is None:
        return []
    if not isinstance(bubble_box, (list, tuple)) or len(bubble_box) < 4:
        return []

    gh, gw = gray.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bubble_box[:4]]
    x1 = max(0, min(gw, x1))
    x2 = max(0, min(gw, x2))
    y1 = max(0, min(gh, y1))
    y2 = max(0, min(gh, y2))
    bw = x2 - x1
    bh = y2 - y1
    if min(bw, bh) < 36:
        return []

    patch = gray[y1:y2, x1:x2]
    if float(np.median(patch)) < 120.0:
        return []

    # 0) Explicit panel-gutter check
    if bw >= 48:
        vx1, vx2 = max(4, int(0.18 * bw)), min(bw - 4, int(0.82 * bw))
        if vx2 > vx1:
            col_dark = np.mean(patch[:, vx1:vx2] < 95, axis=0)
            best_vx_rel = int(np.argmax(col_dark))
            if float(col_dark[best_vx_rel]) >= 0.75:
                sx = vx1 + best_vx_rel
                if sx >= 16 and (bw - sx) >= 16:
                    m_left = np.zeros((bh, bw), dtype=bool)
                    m_left[:, :sx] = True
                    m_right = np.zeros((bh, bw), dtype=bool)
                    m_right[:, sx:] = True
                    return [
                        (m_left, [x1, y1, x1 + sx, y2]),
                        (m_right, [x1 + sx, y1, x2, y2]),
                    ]
    if bh >= 48:
        hy1, hy2 = max(4, int(0.18 * bh)), min(bh - 4, int(0.82 * bh))
        if hy2 > hy1:
            row_dark = np.mean(patch[hy1:hy2, :] < 95, axis=1)
            best_hy_rel = int(np.argmax(row_dark))
            if float(row_dark[best_hy_rel]) >= 0.75:
                sy = hy1 + best_hy_rel
                if sy >= 16 and (bh - sy) >= 16:
                    m_top = np.zeros((bh, bw), dtype=bool)
                    m_top[:sy, :] = True
                    m_bot = np.zeros((bh, bw), dtype=bool)
                    m_bot[sy:, :] = True
                    return [
                        (m_top, [x1, y1, x2, y1 + sy]),
                        (m_bot, [x1, y1 + sy, x2, y2]),
                    ]

    white = (patch > 185).astype(np.uint8)
    if mask_u8 is not None and mask_u8.size > 0 and mask_u8.shape[0] >= y2 and mask_u8.shape[1] >= x2:
        mask_patch = (mask_u8[y1:y2, x1:x2] > 25).astype(np.uint8)
        white = np.maximum(white, mask_patch)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    if num_labels <= 1:
        return []

    min_comp_area = max(120, int(0.08 * bw * bh))
    cy1_c, cy2_c = int(0.15 * bh), max(int(0.15 * bh) + 1, int(0.85 * bh))
    cx1_c, cx2_c = int(0.15 * bw), max(int(0.15 * bw) + 1, int(0.85 * bw))
    center_mask = np.zeros((bh, bw), dtype=bool)
    center_mask[cy1_c:cy2_c, cx1_c:cx2_c] = True

    interior_lobes = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_comp_area:
            continue
        comp_m = (labels == lbl)
        if not np.any(comp_m & center_mask):
            continue
        lx1 = int(stats[lbl, cv2.CC_STAT_LEFT])
        ly1 = int(stats[lbl, cv2.CC_STAT_TOP])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        touches_edges = int(lx1 <= 1) + int(ly1 <= 1) + int(lx1 + lw >= bw - 1) + int(ly1 + lh >= bh - 1)
        touches_opposite = (lx1 <= 1 and lx1 + lw >= bw - 1) or (ly1 <= 1 and ly1 + lh >= bh - 1)
        if touches_edges >= 3 or touches_opposite:
            continue
        if lw >= 14 and lh >= 14:
            interior_lobes.append((comp_m, [x1 + lx1, y1 + ly1, x1 + lx1 + lw, y1 + ly1 + lh]))

    if len(interior_lobes) >= 2:
        return interior_lobes

    cy1, cy2 = int(0.20 * bh), max(int(0.20 * bh) + 1, int(0.80 * bh))
    cx1, cx2 = int(0.20 * bw), max(int(0.20 * bw) + 1, int(0.80 * bw))
    center_lbls = labels[cy1:cy2, cx1:cx2].ravel()
    center_pos = center_lbls[center_lbls > 0]
    if center_pos.size > 0:
        counts = np.bincount(center_pos)
        main_lbl = int(np.argmax(counts))
    else:
        main_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    main_comp = (labels == main_lbl).astype(np.uint8)
    k_sz = max(5, int(0.04 * min(bw, bh)))
    if k_sz % 2 == 0:
        k_sz += 1
    ellipse_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    main_comp = cv2.morphologyEx(main_comp, cv2.MORPH_CLOSE, ellipse_kernel)
    contours, _ = cv2.findContours(main_comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(main_comp, contours, -1, 1, thickness=-1)

    if np.all(main_comp > 0):
        return []

    dist = cv2.distanceTransform(main_comp, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (5, 5), 0)
    max_dist = float(dist.max())
    if max_dist < 10.0:
        return []

    peak_thresh = max(10.0, 0.28 * max_dist)
    ys_p, xs_p = np.where(dist >= peak_thresh)
    if ys_p.size < 2:
        return []

    vals = dist[ys_p, xs_p]
    order = np.argsort(vals)[::-1]
    nms_r = max(14, int(0.25 * min(bw, bh)))
    nms_r2 = nms_r * nms_r

    cand_peaks = []
    for idx in order:
        py, px = int(ys_p[idx]), int(xs_p[idx])
        too_close = False
        for ky, kx in cand_peaks:
            if (py - ky) * (py - ky) + (px - kx) * (px - kx) < nms_r2:
                too_close = True
                break
        if not too_close:
            cand_peaks.append((py, px))
            if len(cand_peaks) >= 8:
                break

    if len(cand_peaks) < 2:
        return []

    surviving_peaks = [cand_peaks[0]]
    for py, px in cand_peaks[1:]:
        distinct = True
        for ky, kx in surviving_peaks:
            seg_len = int(max(16, np.hypot(py - ky, px - kx)))
            ys_seg = np.clip(np.round(np.linspace(ky, py, seg_len)).astype(np.int32), 0, bh - 1)
            xs_seg = np.clip(np.round(np.linspace(kx, px, seg_len)).astype(np.int32), 0, bw - 1)
            saddle = float(np.min(dist[ys_seg, xs_seg]))
            min_peak = float(min(dist[py, px], dist[ky, kx]))
            has_border_crossing = bool(np.any((patch[ys_seg, xs_seg] < 110) & (main_comp[ys_seg, xs_seg] == 0)))
            if saddle > 0.68 * min_peak and not has_border_crossing:
                distinct = False
                break
        if distinct:
            surviving_peaks.append((py, px))
            if len(surviving_peaks) >= 4:
                break

    if len(surviving_peaks) < 2:
        return []

    ys_m, xs_m = np.where(main_comp > 0)
    if ys_m.size == 0:
        return []
    peaks_arr = np.asarray(surviving_peaks, dtype=np.float32)
    peak_radii2 = np.asarray([float(dist[py, px]) ** 2 for py, px in surviving_peaks], dtype=np.float32)
    pts_arr = np.stack([ys_m, xs_m], axis=1).astype(np.float32)
    d2 = np.sum((pts_arr[:, None, :] - peaks_arr[None, :, :]) ** 2, axis=2) - peak_radii2[None, :]
    nearest_k = np.argmin(d2, axis=1)

    out_lobes = []
    for p_idx in range(len(surviving_peaks)):
        sel = (nearest_k == p_idx)
        if not np.any(sel):
            continue
        lobe_mask = np.zeros((bh, bw), dtype=bool)
        lobe_mask[ys_m[sel], xs_m[sel]] = True
        ys_l, xs_l = ys_m[sel], xs_m[sel]
        lx1 = x1 + int(xs_l.min())
        ly1 = y1 + int(ys_l.min())
        lx2 = x1 + int(xs_l.max()) + 1
        ly2 = y1 + int(ys_l.max()) + 1
        if lx2 > lx1 + 4 and ly2 > ly1 + 4:
            out_lobes.append((lobe_mask, [lx1, ly1, lx2, ly2]))

    if len(out_lobes) < 2:
        return []
    return out_lobes
