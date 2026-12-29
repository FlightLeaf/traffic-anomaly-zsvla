"""Automatic two-level road mask builder (Segmentation + Traffic Heatmap fusion).

Supports two commercial-friendly segmentation backends on a clean car-free median
background, fused with D-FINE-M motor-vehicle ground-contact trajectories:
- `oneformer`: `shi-labs/oneformer_ade20k_swin_large` (MIT, ADE20K BSD-3-Clause)
- `sam2`: `facebook/sam2.1-hiera-small` (Apache-2.0, auto-prompted from heatmap)
- `both`: runs both sequentially (releasing VRAM between runs) and renders a
  side-by-side comparison grid for visual selection.

Produces two calibrated binary masks:
1. `full_road_mask.png`: Complete drivable motorized road mask (near/mid/far +
   cross-lanes, excluding off-road parking lots/plazas without traffic).
2. `effective_debris_mask.png`: Effective static-debris perception ROI cropped
   by perspective vehicle-width cutoff (eliminating far unresolvable horizon).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np

from .dfine_detector import DFineClosedSetDetector
from .dual_rate_bg import BBoxXYXY

SegBackend = Literal["oneformer", "sam2", "both"]


@dataclass(slots=True)
class RoadMaskConfig:
    """Configuration for two-level automatic road mask generation."""

    oneformer_model_id: str = "shi-labs/oneformer_ade20k_swin_large"
    sam2_model_id: str = "facebook/sam2.1-hiera-small"
    dfine_model_id: str = "ustc-community/dfine-medium-coco"
    median_samples: int = 45
    heatmap_stride: int = 2
    dfine_conf_thresh: float = 0.35
    dfine_batch_size: int = 8
    ground_strip_ratio: float = 0.22
    ground_inset_ratio: float = 0.10
    traffic_min_hits: float = 2.0
    core_traffic_min_hits: float = 5.0
    min_component_traffic_px: int = 120
    close_kernel_size: int = 21
    min_car_width_px: float = 38.0
    effective_y_min_norm: float | None = None
    sam_num_pos_points: int = 10
    sam_num_neg_points: int = 10
    sam_min_pos_hits: float = 5.0
    vram_fraction: float = 0.50


@dataclass(slots=True)
class TwoLevelRoadMasks:
    """Two-level road masks plus diagnostic metadata."""

    backend: str
    raw_seg_mask: np.ndarray
    full_road_mask: np.ndarray
    effective_debris_mask: np.ndarray
    effective_y_cutoff: int
    effective_y_cutoff_norm: float
    full_coverage_pct: float
    effective_coverage_pct: float
    seg_latency_ms: float
    prompt_points: list[tuple[int, int, int]] | None = None


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_median_background(
    video_path: Path,
    width: int,
    height: int,
    num_samples: int = 45,
    start_sec: float = 0.0,
    duration_sec: float = 60.0,
) -> tuple[np.ndarray, float, int]:
    """Compute a clean car-free road background via temporal pixel-wise median."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 12.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(start_sec * fps)))
    end_f = (
        min(total_frames, start_f + int(round(duration_sec * fps)))
        if duration_sec > 0
        else total_frames
    )
    end_f = max(start_f + 1, end_f)
    sample_indices = np.unique(
        np.linspace(start_f, end_f - 1, max(3, num_samples)).astype(int)
    )

    frames: list[np.ndarray] = []
    try:
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, raw = cap.read()
            if not ok:
                continue
            resized = (
                cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
                if (raw.shape[1] != width or raw.shape[0] != height)
                else raw
            )
            frames.append(resized)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames readable from {video_path}")

    median_bgr = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    return median_bgr, fps, end_f - start_f


def accumulate_ground_contact_heatmap(
    height: int,
    width: int,
    per_frame_motor_boxes: Sequence[Sequence[BBoxXYXY]],
    ground_strip_ratio: float = 0.22,
    ground_inset_ratio: float = 0.10,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Accumulate bottom ground-contact strips of motor vehicles into a heatmap.

    Returns:
        (heatmap_float32, list of (y_bottom, box_width) perspective scale samples)
    """
    heatmap = np.zeros((height, width), dtype=np.float32)
    scale_samples: list[tuple[int, int]] = []

    for boxes in per_frame_motor_boxes:
        for x1, y1, x2, y2 in boxes:
            bw = x2 - x1
            bh = y2 - y1
            if bw < 6 or bh < 6:
                continue
            scale_samples.append((y2, bw))
            inset_x = int(round(bw * ground_inset_ratio))
            gx1 = max(0, min(width - 1, x1 + inset_x))
            gx2 = max(gx1 + 1, min(width, x2 - inset_x))
            strip_h = max(3, int(round(bh * ground_strip_ratio)))
            gy1 = max(0, y2 - strip_h)
            gy2 = min(height, y2)
            heatmap[gy1:gy2, gx1:gx2] += 1.0

    return heatmap, scale_samples


def estimate_effective_y_cutoff(
    height: int,
    scale_samples: Sequence[tuple[int, int]],
    min_car_width_px: float = 52.0,
    manual_y_min_norm: float | None = None,
) -> int:
    """Estimate top Y cutoff where motor vehicles remain large enough for debris ROI."""
    if manual_y_min_norm is not None:
        return int(np.clip(round(manual_y_min_norm * height), 0, height - 1))

    if len(scale_samples) < 10:
        return int(round(0.24 * height))

    num_bins = 20
    bin_h = height / float(num_bins)
    binned_widths: list[list[int]] = [[] for _ in range(num_bins)]
    for yb, bw in scale_samples:
        b = int(np.clip(int(yb / bin_h), 0, num_bins - 1))
        binned_widths[b].append(bw)

    # Scan from top (far) to bottom (near) for the first populated bin whose
    # median vehicle width meets `min_car_width_px`.
    for b in range(num_bins):
        if len(binned_widths[b]) >= 5 and float(np.median(binned_widths[b])) >= (
            min_car_width_px
        ):
            return int(round(b * bin_h))

    return int(round(0.24 * height))


def extract_oneformer_road_label_ids(
    id2label: dict[int | str, str],
) -> list[int]:
    """Extract road/route class IDs from ADE20K-style comma-separated label maps.

    In ADE20K, class 6 is named ``"road, route"`` while class 54 is ``"runway"``.
    Token-splitting avoids missing ``"road, route"`` and excludes airport runways.
    """
    road_ids: list[int] = []
    for k, v in id2label.items():
        tokens = {tok.strip().lower() for tok in str(v).replace("/", ",").split(",")}
        if tokens & {"road", "route"}:
            road_ids.append(int(k))
    return sorted(road_ids) if road_ids else [6]


def _detect_green_nonmotor_mask(clean_bg_bgr: np.ndarray) -> np.ndarray:
    """Detect green painted non-motorized zones and roadside foliage in HSV."""
    hsv = cv2.cvtColor(clean_bg_bgr, cv2.COLOR_BGR2HSV)
    green = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 2] >= 40)
    ).astype(np.uint8) * 255
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(green, cv2.MORPH_OPEN, open_k)


def sample_sam_prompts_from_heatmap(
    heatmap: np.ndarray,
    num_pos: int = 10,
    num_neg: int = 10,
    min_pos_hits: float = 5.0,
    clean_bg_bgr: np.ndarray | None = None,
    edge_margin_ratio: float = 0.04,
) -> list[tuple[int, int, int]]:
    """Auto-sample spatially distributed (x, y, label) prompts for SAM 2.1.

    Positive points (label=1) are picked greedily from high-confidence traffic
    heatmap peaks away from extreme horizontal frame edges; negative points
    (label=0) combine zero-traffic green non-motorized/foliage interiors (when
    ``clean_bg_bgr`` is given) with outer-margin and sky grid candidates.
    """
    h, w = heatmap.shape[:2]
    smooth = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=7.0)
    nz = smooth[smooth > 0]
    adaptive_floor = float(np.percentile(nz, 95)) * 0.08 if nz.size > 0 else 0.0
    eff_min_hits = max(float(min_pos_hits), adaptive_floor)

    margin_x = int(round(w * edge_margin_ratio))
    valid_pos = smooth >= eff_min_hits
    if margin_x > 0 and (w - 2 * margin_x) > 10:
        valid_pos[:, :margin_x] = False
        valid_pos[:, w - margin_x :] = False
    pos_candidates = np.argwhere(valid_pos)

    prompts: list[tuple[int, int, int]] = []
    min_dist_sq = float((min(h, w) * 0.11) ** 2)

    if len(pos_candidates) > 0:
        vals = smooth[pos_candidates[:, 0], pos_candidates[:, 1]]
        order = np.argsort(-vals)
        # Subsample for speed while preserving top peaks
        stride = max(1, len(order) // 8000)
        selected_pos: list[tuple[int, int]] = []
        for idx in order[::stride]:
            py, px = int(pos_candidates[idx, 0]), int(pos_candidates[idx, 1])
            if all(
                (px - sx) ** 2 + (py - sy) ** 2 >= min_dist_sq
                for sx, sy in selected_pos
            ):
                selected_pos.append((px, py))
                prompts.append((px, py, 1))
                if len(selected_pos) >= num_pos:
                    break

    # Negative points: zero-traffic pixels dilated away from any vehicle footprint
    traffic_bin = (heatmap > 0).astype(np.uint8) * 255
    safety_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    non_traffic = cv2.bitwise_not(cv2.dilate(traffic_bin, safety_kernel))

    selected_neg: list[tuple[int, int]] = []
    neg_min_dist_sq = float((min(h, w) * 0.09) ** 2)

    # Priority negative points inside zero-traffic green non-motorized / foliage zones
    if clean_bg_bgr is not None and num_neg > 0:
        green_non_traffic = cv2.bitwise_and(
            _detect_green_nonmotor_mask(clean_bg_bgr), non_traffic
        )
        # Exclude upper sky/trees slightly so at least mid/lower green zones get focus
        dist_map = cv2.distanceTransform(green_non_traffic, cv2.DIST_L2, 5)
        max_green_neg = min(3, max(1, num_neg // 3))
        green_cand = np.argwhere(dist_map >= 10.0)
        if len(green_cand) > 0:
            # Prefer large interior regions in mid/lower half (y >= 0.35)
            dvals = dist_map[green_cand[:, 0], green_cand[:, 1]]
            y_weight = np.where(green_cand[:, 0] >= int(0.35 * h), 1.5, 0.7)
            g_order = np.argsort(-(dvals * y_weight))
            g_stride = max(1, len(g_order) // 4000)
            green_added = 0
            for idx in g_order[::g_stride]:
                py, px = int(green_cand[idx, 0]), int(green_cand[idx, 1])
                if all(
                    (px - sx) ** 2 + (py - sy) ** 2 >= neg_min_dist_sq
                    for sx, sy in selected_neg
                ):
                    selected_neg.append((px, py))
                    prompts.append((px, py, 0))
                    green_added += 1
                    if green_added >= max_green_neg or len(selected_neg) >= num_neg:
                        break

    # Candidate grid across top sky/buildings and outer left/right margins
    neg_grid_norm = [
        (0.08, 0.08),
        (0.50, 0.06),
        (0.90, 0.08),
        (0.88, 0.28),
        (0.84, 0.52),
        (0.92, 0.55),
        (0.94, 0.72),
        (0.04, 0.25),
        (0.04, 0.48),
        (0.76, 0.18),
        (0.20, 0.10),
        (0.82, 0.64),
    ]
    for nx, ny in neg_grid_norm:
        if len(selected_neg) >= num_neg:
            break
        px = int(np.clip(round(nx * w), 0, w - 1))
        py = int(np.clip(round(ny * h), 0, h - 1))
        if non_traffic[py, px] > 0 and all(
            (px - sx) ** 2 + (py - sy) ** 2 >= neg_min_dist_sq
            for sx, sy in selected_neg
        ):
            selected_neg.append((px, py))
            prompts.append((px, py, 0))

    return prompts


def _fill_small_holes(mask_u8: np.ndarray, max_hole_area: int = 2500) -> np.ndarray:
    """Fill internal holes smaller than `max_hole_area` inside a binary mask."""
    inv = cv2.bitwise_not(mask_u8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = mask_u8.shape
    out = mask_u8.copy()
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        touches_border = x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h
        if not touches_border and area <= max_hole_area:
            out[labels == lbl] = 255
    return out


def fuse_two_level_road_masks(
    seg_road_mask_u8: np.ndarray,
    heatmap: np.ndarray,
    scale_samples: Sequence[tuple[int, int]],
    config: RoadMaskConfig,
    backend: str,
    seg_latency_ms: float = 0.0,
    prompt_points: list[tuple[int, int, int]] | None = None,
) -> TwoLevelRoadMasks:
    """Fuse segmentation road mask with traffic heatmap into Level-1 & Level-2 masks."""
    h, w = seg_road_mask_u8.shape[:2]
    seg_bin = (seg_road_mask_u8 > 0).astype(np.uint8) * 255

    # Close thin lane-marking gaps before connected-component validation without
    # bridging separated off-road parking lots across wide curbs.
    pre_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    seg_clean = cv2.morphologyEx(seg_bin, cv2.MORPH_CLOSE, pre_close_k)

    # Traffic support & high-confidence drivable core
    traffic_support = (heatmap >= config.traffic_min_hits).astype(np.uint8) * 255
    support_dilated = cv2.dilate(
        traffic_support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    traffic_core = (heatmap >= config.core_traffic_min_hits).astype(np.uint8) * 255
    traffic_core = cv2.morphologyEx(
        traffic_core,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )

    # Keep only semantic road components that overlap real traffic trajectories
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        seg_clean, connectivity=8
    )
    validated_seg = np.zeros((h, w), dtype=np.uint8)
    has_traffic = cv2.countNonZero(traffic_support) > 0
    for lbl in range(1, num_labels):
        comp = labels == lbl
        if has_traffic:
            overlap_px = int(np.count_nonzero(comp & (support_dilated > 0)))
            if overlap_px < config.min_component_traffic_px:
                continue
        validated_seg[comp] = 255

    # Level-1: Full drivable road mask (validated semantic + high-confidence core)
    # Seal wider raised yellow lane-divider slits (e.g., 10-15 px) after off-road
    # component rejection so valid lanes form a contiguous drivable mask.
    final_k = max(3, int(config.close_kernel_size) | 1)
    final_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (final_k, final_k))
    full_road = cv2.bitwise_or(validated_seg, traffic_core)
    full_road = cv2.morphologyEx(full_road, cv2.MORPH_CLOSE, final_close_k)
    full_road = _fill_small_holes(full_road, max_hole_area=int(h * w * 0.008))

    # Level-2: Effective debris perception ROI (perspective depth cutoff)
    y_cutoff = estimate_effective_y_cutoff(
        height=h,
        scale_samples=scale_samples,
        min_car_width_px=config.min_car_width_px,
        manual_y_min_norm=config.effective_y_min_norm,
    )
    effective_mask = full_road.copy()
    if y_cutoff > 0:
        effective_mask[0:y_cutoff, :] = 0

    # Remove tiny disconnected slivers left along the cutoff line
    n_eff, eff_labels, eff_stats, _ = cv2.connectedComponentsWithStats(
        effective_mask, connectivity=8
    )
    min_eff_comp = max(500, int(h * w * 0.002))
    cleaned_eff = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, n_eff):
        if int(eff_stats[lbl, cv2.CC_STAT_AREA]) >= min_eff_comp:
            cleaned_eff[eff_labels == lbl] = 255

    total_px = float(max(1, h * w))
    full_pct = round(100.0 * cv2.countNonZero(full_road) / total_px, 2)
    eff_pct = round(100.0 * cv2.countNonZero(cleaned_eff) / total_px, 2)

    return TwoLevelRoadMasks(
        backend=backend,
        raw_seg_mask=seg_bin,
        full_road_mask=full_road,
        effective_debris_mask=cleaned_eff,
        effective_y_cutoff=y_cutoff,
        effective_y_cutoff_norm=round(y_cutoff / float(h), 4),
        full_coverage_pct=full_pct,
        effective_coverage_pct=eff_pct,
        seg_latency_ms=round(seg_latency_ms, 2),
        prompt_points=prompt_points,
    )


def mask_to_normalized_polygon(
    mask_u8: np.ndarray,
    epsilon_ratio: float = 0.006,
) -> list[list[float]]:
    """Convert the largest contour of a binary mask into a simplified [0,1] polygon."""
    h, w = mask_u8.shape[:2]
    contours, _ = cv2.findContours(
        (mask_u8 > 0).astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    eps = epsilon_ratio * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True)
    return [
        [round(float(pt[0][0]) / w, 4), round(float(pt[0][1]) / h, 4)] for pt in approx
    ]


def segment_road_oneformer(
    clean_bg_bgr: np.ndarray,
    model_id: str = "shi-labs/oneformer_ade20k_swin_large",
    device: str = "auto",
) -> tuple[np.ndarray, float]:
    """Segment drivable road pixels on clean background using OneFormer-ADE20K (MIT)."""
    import torch
    from PIL import Image
    from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    t0 = time.perf_counter()
    processor = OneFormerProcessor.from_pretrained(model_id)
    model = OneFormerForUniversalSegmentation.from_pretrained(model_id)
    model.eval()
    model.to(dev)

    h, w = clean_bg_bgr.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(clean_bg_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_img, task_inputs=["semantic"], return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        seg_map = (
            processor.post_process_semantic_segmentation(
                outputs, target_sizes=[(h, w)]
            )[0]
            .cpu()
            .numpy()
        )

    road_ids = extract_oneformer_road_label_ids(model.config.id2label)
    road_mask = np.isin(seg_map, road_ids).astype(np.uint8) * 255
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    del model, processor, inputs, outputs
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return road_mask, elapsed_ms


def segment_road_sam2(
    clean_bg_bgr: np.ndarray,
    heatmap: np.ndarray,
    model_id: str = "facebook/sam2.1-hiera-small",
    num_pos: int = 10,
    num_neg: int = 10,
    min_pos_hits: float = 5.0,
    device: str = "auto",
) -> tuple[np.ndarray, list[tuple[int, int, int]], float]:
    """Segment road pixels on clean background using SAM 2.1 auto-prompts."""
    import torch
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    prompts = sample_sam_prompts_from_heatmap(
        heatmap,
        num_pos=num_pos,
        num_neg=num_neg,
        min_pos_hits=min_pos_hits,
        clean_bg_bgr=clean_bg_bgr,
    )
    if not prompts:
        h, w = clean_bg_bgr.shape[:2]
        return np.zeros((h, w), dtype=np.uint8), [], 0.0

    t0 = time.perf_counter()
    processor = Sam2Processor.from_pretrained(model_id)
    model = Sam2Model.from_pretrained(model_id)
    model.eval()
    model.to(dev)

    pil_img = Image.fromarray(cv2.cvtColor(clean_bg_bgr, cv2.COLOR_BGR2RGB))
    pts_xy = [[p[0], p[1]] for p in prompts]
    pts_lbl = [p[2] for p in prompts]

    inputs = processor(
        images=pil_img,
        input_points=[[pts_xy]],
        input_labels=[[pts_lbl]],
        return_tensors="pt",
    )
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        masks_list = processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
        )
        # masks_list[0] shape: (num_objects=1, num_multimask=3, H, W)
        cand_masks = masks_list[0][0].numpy() > 0
        iou_scores = outputs.iou_scores[0, 0].float().cpu().numpy()

    # Pick the multimask candidate maximizing overlap with traffic heatmap while
    # penalizing sky bleed and zero-traffic green non-motorized zone bleed
    traffic_bin = heatmap >= 2.0
    green_non_traffic = (_detect_green_nonmotor_mask(clean_bg_bgr) > 0) & (
        heatmap <= 0.0
    )
    green_total = float(np.count_nonzero(green_non_traffic))
    best_mask = cand_masks[int(np.argmax(iou_scores))]
    if np.any(traffic_bin):
        best_score = -1.0
        for m, iou_s in zip(cand_masks, iou_scores):
            inter = float(np.count_nonzero(m & traffic_bin))
            recall = inter / max(1.0, float(np.count_nonzero(traffic_bin)))
            # Penalize masks that bleed excessively into zero-traffic sky (top 15%)
            sky_bleed = float(np.mean(m[0 : max(1, int(m.shape[0] * 0.15)), :]))
            green_bleed = (
                float(np.count_nonzero(m & green_non_traffic)) / green_total
                if green_total >= 500.0
                else 0.0
            )
            score = recall + 0.25 * float(iou_s) - 1.5 * sky_bleed - 0.6 * green_bleed
            if score > best_score:
                best_score = score
                best_mask = m

    road_mask = best_mask.astype(np.uint8) * 255
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    del model, processor, inputs, outputs
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return road_mask, prompts, elapsed_ms


def _render_mask_overlay(
    bg_bgr: np.ndarray,
    full_mask: np.ndarray,
    eff_mask: np.ndarray,
    y_cutoff: int,
    title: str,
    prompts: list[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Render two-level mask overlay (Cyan=Full Road, Green=Effective Debris ROI)."""
    vis = bg_bgr.copy()
    overlay = vis.copy()
    # Level-1 full road in cyan-blue; Level-2 effective debris ROI in vivid green
    overlay[full_mask > 0] = (220, 175, 40)
    overlay[eff_mask > 0] = (50, 200, 60)
    cv2.addWeighted(overlay, 0.38, vis, 0.62, 0.0, vis)

    c_full, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_eff, _ = cv2.findContours(eff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, c_full, -1, (255, 210, 50), 2, cv2.LINE_AA)
    cv2.drawContours(vis, c_eff, -1, (60, 255, 90), 2, cv2.LINE_AA)

    # Dashed effective depth cutoff line
    w = vis.shape[1]
    for dx in range(0, w, 16):
        cv2.line(vis, (dx, y_cutoff), (min(dx + 9, w - 1), y_cutoff), (0, 220, 255), 2)

    if prompts:
        for px, py, lbl in prompts:
            col = (0, 255, 0) if lbl == 1 else (0, 60, 255)
            cv2.circle(vis, (px, py), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 5, col, -1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (w, 34), (20, 25, 35), -1)
    cv2.putText(
        vis,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def _render_heatmap_tile(bg_bgr: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    h, w = bg_bgr.shape[:2]
    max_v = (
        float(np.percentile(heatmap[heatmap > 0], 98)) if np.any(heatmap > 0) else 1.0
    )
    norm = np.clip(heatmap / max(max_v, 1.0), 0.0, 1.0)
    heat_u8 = (norm * 255).astype(np.uint8)
    heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    vis = bg_bgr.copy()
    mask = heatmap > 0
    vis[mask] = cv2.addWeighted(bg_bgr, 0.40, heat_col, 0.60, 0.0)[mask]
    cv2.rectangle(vis, (0, 0), (w, 34), (20, 25, 35), -1)
    cv2.putText(
        vis,
        "2. D-FINE-M Motor-Vehicle Tire Ground-Contact Heatmap",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def run_builder(args: argparse.Namespace) -> dict:
    """Execute end-to-end two-level automatic road mask generation."""
    video_path = Path(args.video)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = RoadMaskConfig(
        oneformer_model_id=args.oneformer_model,
        sam2_model_id=args.sam2_model,
        dfine_model_id=args.dfine_model,
        median_samples=args.median_samples,
        heatmap_stride=args.heatmap_stride,
        close_kernel_size=args.close_kernel_size,
        min_car_width_px=args.min_car_width_px,
        effective_y_min_norm=args.effective_y_min_norm,
        vram_fraction=args.vram_fraction,
    )

    t_all = time.perf_counter()

    # 1. Clean car-free median background
    clean_bg, fps, clip_frames = extract_median_background(
        video_path,
        width=args.width,
        height=args.height,
        num_samples=cfg.median_samples,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
    )
    clean_bg_path = out_dir / "clean_bg.png"
    cv2.imwrite(str(clean_bg_path), clean_bg)

    # 2. D-FINE-M motor-vehicle ground-contact heatmap
    cap = cv2.VideoCapture(str(video_path))
    start_f = max(0, int(round(args.start_sec * fps)))
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    sampled_frames: list[np.ndarray] = []
    f_idx = 0
    try:
        while f_idx < clip_frames:
            ok, raw = cap.read()
            if not ok:
                break
            if f_idx % max(1, cfg.heatmap_stride) == 0:
                resized = (
                    cv2.resize(
                        raw, (args.width, args.height), interpolation=cv2.INTER_AREA
                    )
                    if (raw.shape[1] != args.width or raw.shape[0] != args.height)
                    else raw
                )
                sampled_frames.append(resized)
            f_idx += 1
    finally:
        cap.release()

    per_frame_motor_boxes: list[list[BBoxXYXY]] = []
    t_det0 = time.perf_counter()
    with DFineClosedSetDetector(
        model_id=cfg.dfine_model_id,
        conf_thresh=cfg.dfine_conf_thresh,
        device=args.device,
        use_fp16=True,
        vram_fraction=cfg.vram_fraction,
    ) as detector:
        for i in range(0, len(sampled_frames), cfg.dfine_batch_size):
            batch = sampled_frames[i : i + cfg.dfine_batch_size]
            dets_batch, _ = detector.detect_batch(batch)
            for dets in dets_batch:
                per_frame_motor_boxes.append(
                    [d.bbox_xyxy for d in dets if d.base_group == "motor_vehicle"]
                )
        det_stats = detector.get_stats()
    det_total_s = time.perf_counter() - t_det0

    heatmap, scale_samples = accumulate_ground_contact_heatmap(
        height=args.height,
        width=args.width,
        per_frame_motor_boxes=per_frame_motor_boxes,
        ground_strip_ratio=cfg.ground_strip_ratio,
        ground_inset_ratio=cfg.ground_inset_ratio,
    )
    heatmap_vis = _render_heatmap_tile(clean_bg, heatmap)
    cv2.imwrite(str(out_dir / "traffic_heatmap.png"), heatmap_vis)

    # 3. Run selected commercial-friendly segmentation backend(s)
    backends: list[str] = (
        ["oneformer", "sam2"] if args.backend == "both" else [args.backend]
    )
    results_by_backend: dict[str, TwoLevelRoadMasks] = {}
    overlays_by_backend: dict[str, np.ndarray] = {}
    meta_backends: dict[str, dict] = {}

    for b in backends:
        if b == "oneformer":
            raw_seg, seg_ms = segment_road_oneformer(
                clean_bg, model_id=cfg.oneformer_model_id, device=args.device
            )
            prompts = None
        else:
            raw_seg, prompts, seg_ms = segment_road_sam2(
                clean_bg,
                heatmap,
                model_id=cfg.sam2_model_id,
                num_pos=cfg.sam_num_pos_points,
                num_neg=cfg.sam_num_neg_points,
                min_pos_hits=cfg.sam_min_pos_hits,
                device=args.device,
            )

        res = fuse_two_level_road_masks(
            seg_road_mask_u8=raw_seg,
            heatmap=heatmap,
            scale_samples=scale_samples,
            config=cfg,
            backend=b,
            seg_latency_ms=seg_ms,
            prompt_points=prompts,
        )
        results_by_backend[b] = res

        sub_dir = out_dir / b
        sub_dir.mkdir(parents=True, exist_ok=True)
        raw_p = sub_dir / "raw_seg_mask.png"
        full_p = sub_dir / "full_road_mask.png"
        eff_p = sub_dir / "effective_debris_mask.png"
        cv2.imwrite(str(raw_p), res.raw_seg_mask)
        cv2.imwrite(str(full_p), res.full_road_mask)
        cv2.imwrite(str(eff_p), res.effective_debris_mask)

        full_poly = mask_to_normalized_polygon(res.full_road_mask)
        eff_poly = mask_to_normalized_polygon(res.effective_debris_mask)
        (sub_dir / "full_road_polygon.json").write_text(
            json.dumps({"road_roi_norm": full_poly}, indent=2),
            encoding="utf-8",
        )
        (sub_dir / "effective_debris_polygon.json").write_text(
            json.dumps({"road_roi_norm": eff_poly}, indent=2),
            encoding="utf-8",
        )

        prefix = (
            "3. OneFormer-ADE20K (MIT)"
            if b == "oneformer"
            else "4. SAM 2.1-Small (Apache-2.0)"
        )
        title = (
            f"{prefix} | Full={res.full_coverage_pct:.1f}% "
            f"Eff={res.effective_coverage_pct:.1f}% "
            f"(y>={res.effective_y_cutoff_norm:.2f})"
        )
        ov = _render_mask_overlay(
            clean_bg,
            res.full_road_mask,
            res.effective_debris_mask,
            res.effective_y_cutoff,
            title=title,
            prompts=prompts,
        )
        cv2.imwrite(str(sub_dir / "overlay_preview.png"), ov)
        overlays_by_backend[b] = ov

        meta_backends[b] = {
            "model_id": (
                cfg.oneformer_model_id if b == "oneformer" else cfg.sam2_model_id
            ),
            "license": "MIT (ADE20K BSD-3-Clause)"
            if b == "oneformer"
            else "Apache-2.0",
            "seg_latency_ms": res.seg_latency_ms,
            "full_coverage_pct": res.full_coverage_pct,
            "effective_coverage_pct": res.effective_coverage_pct,
            "effective_y_cutoff_px": res.effective_y_cutoff,
            "effective_y_cutoff_norm": res.effective_y_cutoff_norm,
            "prompt_points_count": len(prompts) if prompts else 0,
            "full_road_mask_sha256": sha256_file(full_p),
            "effective_debris_mask_sha256": sha256_file(eff_p),
        }

    # 4. Render 2x2 comparison grid: [Clean BG | Heatmap / OneFormer | SAM 2.1]
    tile_w, tile_h = 640, 360
    t1 = clean_bg.copy()
    cv2.rectangle(t1, (0, 0), (args.width, 34), (20, 25, 35), -1)
    cv2.putText(
        t1,
        f"1. Car-Free Temporal Median Background ({cfg.median_samples} frames)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    t1_s = cv2.resize(t1, (tile_w, tile_h))
    t2_s = cv2.resize(heatmap_vis, (tile_w, tile_h))

    if args.backend == "both":
        t3_s = cv2.resize(overlays_by_backend["oneformer"], (tile_w, tile_h))
        t4_s = cv2.resize(overlays_by_backend["sam2"], (tile_w, tile_h))
    else:
        only_b = backends[0]
        t3_s = cv2.resize(overlays_by_backend[only_b], (tile_w, tile_h))
        # Show binary effective mask on bottom-right in single-backend mode
        eff_bgr = cv2.cvtColor(
            results_by_backend[only_b].effective_debris_mask, cv2.COLOR_GRAY2BGR
        )
        t4_s = cv2.resize(eff_bgr, (tile_w, tile_h))

    comp_path = out_dir / "road_mask_comparison.png"
    quad = np.vstack([np.hstack([t1_s, t2_s]), np.hstack([t3_s, t4_s])])
    cv2.imwrite(str(comp_path), quad)

    meta = {
        "video": str(video_path),
        "resolution": f"{args.width}x{args.height}",
        "clip_frames": clip_frames,
        "heatmap_sampled_frames": len(sampled_frames),
        "motor_vehicle_boxes_total": len(scale_samples),
        "dfine_heatmap_sec": round(det_total_s, 2),
        "dfine_peak_vram_mb": det_stats.peak_vram_mb,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "backends": meta_backends,
        "comparison_image": str(comp_path),
    }
    (out_dir / "road_mask_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automatic two-level road mask builder (OneFormer + SAM 2.1)"
    )
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/road_mask")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["oneformer", "sam2", "both"],
        default="both",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--median-samples", type=int, default=45)
    parser.add_argument("--heatmap-stride", type=int, default=2)
    parser.add_argument("--close-kernel-size", type=int, default=21)
    parser.add_argument("--min-car-width-px", type=float, default=38.0)
    parser.add_argument("--effective-y-min-norm", type=float, default=None)
    parser.add_argument("--vram-fraction", type=float, default=0.50)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--oneformer-model",
        type=str,
        default="shi-labs/oneformer_ade20k_swin_large",
    )
    parser.add_argument(
        "--sam2-model",
        type=str,
        default="facebook/sam2.1-hiera-small",
    )
    parser.add_argument(
        "--dfine-model",
        type=str,
        default="ustc-community/dfine-medium-coco",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_builder(parse_args())
