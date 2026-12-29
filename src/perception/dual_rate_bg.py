"""Dual-rate background subtraction with chromaticity/texture shadow suppression.

Implements the CPU-side static debris coarse screening pipeline specified in
Research Content 1 (geometric-semantic decoupled perception design):
1. Road ROI masking and dual-rate EMA background modeling (fast + selective slow).
2. Temporal median warmup and edge-consistency ghost unfreezing.
3. Chromaticity (YCrCb) + cached/FG-scoped Sobel gradient dual shadow suppression.
4. Frame-to-frame stillness gating and continuous stationary duration tracking.
5. Illumination surge circuit breaker, backpressure cap, and closed-set IoU filter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

BBoxXYXY = tuple[int, int, int, int]


@dataclass(slots=True)
class DualRateConfig:
    """Hyperparameters for dual-rate background subtraction coarse screening."""

    fps: float = 12.0
    warmup_seconds: float = 3.0
    use_median_warmup: bool = True
    warmup_samples: int = 9
    alpha_fast: float = 0.05
    alpha_slow: float = 0.002
    diff_thresh_slow: float = 24.0
    motion_thresh: float = 12.0
    shadow_chroma_thresh: float = 14.0
    shadow_val_min_ratio: float = 0.45
    shadow_val_max_ratio: float = 0.96
    texture_grad_thresh: float = 18.0
    grad_cache_interval: int = 12
    use_shadow_suppression: bool = True
    enable_ghost_unfreeze: bool = True
    ghost_check_seconds: float = 3.5
    ghost_min_bg_grad: float = 14.0
    ghost_edge_ratio: float = 0.58
    ghost_unfreeze_alpha: float = 1.0
    min_stationary_seconds: float = 2.0
    decay_rate: float = 2.0
    min_area_px: int = 250
    max_area_ratio: float = 0.15
    illumination_surge_ratio: float = 0.35
    surge_cooldown_seconds: float = 2.0
    max_candidates_per_frame: int = 4
    closed_box_iou_thresh: float = 0.15
    closed_box_ioa_thresh: float = 0.50
    morph_open_ksize: int = 3
    morph_close_ksize: int = 7


@dataclass(slots=True)
class StaticCandidate:
    """A stationary non-background candidate extracted by dual-rate screening."""

    candidate_id: int
    bbox_xyxy: BBoxXYXY
    area_px: int
    stationary_seconds: float
    ground_point_xy: tuple[float, float]
    mask: np.ndarray


@dataclass(slots=True)
class FrameResult:
    """Per-frame output including intermediate masks and timing telemetry."""

    frame_index: int
    warming_up: bool
    illumination_surge: bool
    raw_fg_ratio: float
    candidates: list[StaticCandidate] = field(default_factory=list)
    dropped_by_backpressure: int = 0
    suppressed_by_closed_set: int = 0
    ghosts_unfrozen: int = 0
    raw_fg_mask: np.ndarray | None = None
    clean_fg_mask: np.ndarray | None = None
    shadow_mask: np.ndarray | None = None
    stationary_mask: np.ndarray | None = None
    stationary_seconds_map: np.ndarray | None = None
    bg_slow_bgr: np.ndarray | None = None
    bg_ms: float = 0.0
    shadow_ms: float = 0.0
    post_ms: float = 0.0
    total_ms: float = 0.0


def build_roi_mask(
    height: int,
    width: int,
    normalized_polygon: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Build a uint8 (0/255) Road ROI mask from normalized [0, 1] polygon vertices."""
    if not normalized_polygon:
        return np.full((height, width), 255, dtype=np.uint8)
    pts = np.array(
        [
            [
                int(np.clip(round(x * width), 0, width - 1)),
                int(np.clip(round(y * height), 0, height - 1)),
            ]
            for x, y in normalized_polygon
        ],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def compute_iou_xyxy(box_a: BBoxXYXY, box_b: BBoxXYXY) -> float:
    """Compute IoU between two (x1, y1, x2, y2) bounding boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def compute_ioa_xyxy(inner_box: BBoxXYXY, outer_box: BBoxXYXY) -> float:
    """Compute intersection over inner_box area (containment ratio)."""
    ix1 = max(inner_box[0], outer_box[0])
    iy1 = max(inner_box[1], outer_box[1])
    ix2 = min(inner_box[2], outer_box[2])
    iy2 = min(inner_box[3], outer_box[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_inner = max(0, inner_box[2] - inner_box[0]) * max(
        0, inner_box[3] - inner_box[1]
    )
    return float(inter) / float(area_inner) if area_inner > 0 else 0.0


class DualRateBackgroundSubtractor:
    """Dual-rate EMA background subtractor for static traffic anomaly screening."""

    def __init__(
        self,
        config: DualRateConfig | None = None,
        roi_polygon_norm: Sequence[Sequence[float]] | None = None,
        roi_mask_u8: np.ndarray | None = None,
    ) -> None:
        self.config = config or DualRateConfig()
        self.roi_polygon_norm = list(roi_polygon_norm) if roi_polygon_norm else None
        self._external_roi_mask_u8 = (
            roi_mask_u8.copy() if roi_mask_u8 is not None else None
        )

        self._initialized = False
        self._frame_index = 0
        self._height = 0
        self._width = 0
        self._roi_mask_u8: np.ndarray | None = None
        self._roi_area = 1
        self._roi_slice_y = slice(0, 0)
        self._roi_slice_x = slice(0, 0)

        self._bg_fast: np.ndarray | None = None
        self._bg_slow: np.ndarray | None = None
        self._bg_fast_u8: np.ndarray | None = None
        self._bg_slow_u8: np.ndarray | None = None
        self._prev_y_u8: np.ndarray | None = None
        self._stationary_frames: np.ndarray | None = None
        self._surge_cooldown_remaining = 0

        # Cached Sobel gradient magnitude (scaled by 0.25) for bg_slow Y channel
        self._cached_bg_grad: np.ndarray | None = None
        self._bg_grad_age = 0

        # Reservoir for temporal median warmup
        self._warmup_buffer: list[np.ndarray] = []

        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_open_ksize, self.config.morph_open_ksize),
        )
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_close_ksize, self.config.morph_close_ksize),
        )

    @property
    def roi_mask(self) -> np.ndarray | None:
        """Return the active boolean Road ROI mask after initialization."""
        return (self._roi_mask_u8 > 0) if self._roi_mask_u8 is not None else None

    def reset(self) -> None:
        """Reset all internal background and temporal states."""
        self._initialized = False
        self._frame_index = 0
        self._bg_fast = None
        self._bg_slow = None
        self._bg_fast_u8 = None
        self._bg_slow_u8 = None
        self._prev_y_u8 = None
        self._stationary_frames = None
        self._surge_cooldown_remaining = 0
        self._cached_bg_grad = None
        self._bg_grad_age = 0
        self._warmup_buffer.clear()

    def _init_state(self, ycrcb_u8: np.ndarray) -> None:
        self._height, self._width = ycrcb_u8.shape[:2]
        if self._external_roi_mask_u8 is not None:
            ext = self._external_roi_mask_u8
            if ext.ndim == 3:
                ext = cv2.cvtColor(ext, cv2.COLOR_BGR2GRAY)
            if ext.shape[:2] != (self._height, self._width):
                ext = cv2.resize(
                    ext,
                    (self._width, self._height),
                    interpolation=cv2.INTER_NEAREST,
                )
            self._roi_mask_u8 = np.where(ext > 0, 255, 0).astype(np.uint8)
        else:
            self._roi_mask_u8 = build_roi_mask(
                self._height,
                self._width,
                self.roi_polygon_norm,
            )
        self._roi_area = max(1, int(cv2.countNonZero(self._roi_mask_u8)))
        rx, ry, rw, rh = cv2.boundingRect(self._roi_mask_u8)
        if rw == 0 or rh == 0:
            rx, ry, rw, rh = 0, 0, self._width, self._height
        self._roi_slice_y = slice(ry, ry + rh)
        self._roi_slice_x = slice(rx, rx + rw)

        ycrcb_f = ycrcb_u8.astype(np.float32)
        self._bg_fast = ycrcb_f.copy()
        self._bg_slow = ycrcb_f.copy()
        self._bg_fast_u8 = ycrcb_u8.copy()
        self._bg_slow_u8 = ycrcb_u8.copy()
        self._prev_y_u8 = ycrcb_u8[:, :, 0].copy()
        self._stationary_frames = np.zeros(
            (self._height, self._width),
            dtype=np.uint16,
        )
        self._cached_bg_grad = None
        self._bg_grad_age = self.config.grad_cache_interval
        self._warmup_buffer.clear()
        self._initialized = True

    @staticmethod
    def _sobel_mag_scaled(y_u8: np.ndarray) -> np.ndarray:
        """Compute L1 Sobel gradient magnitude scaled by 0.25 to pixel intensity."""
        gx = cv2.Sobel(y_u8, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(y_u8, cv2.CV_16S, 0, 1, ksize=3)
        mag = np.abs(gx, dtype=np.int16).astype(np.float32) + np.abs(
            gy, dtype=np.int16
        ).astype(np.float32)
        mag *= 0.25
        return mag

    def _ensure_bg_grad_cache(self, force: bool = False) -> np.ndarray:
        assert self._bg_slow_u8 is not None
        if (
            force
            or self._cached_bg_grad is None
            or self._bg_grad_age >= max(1, self.config.grad_cache_interval)
        ):
            y_roi = self._bg_slow_u8[self._roi_slice_y, self._roi_slice_x, 0]
            self._cached_bg_grad = self._sobel_mag_scaled(y_roi)
            self._bg_grad_age = 0
        else:
            self._bg_grad_age += 1
        return self._cached_bg_grad

    def _bg_slow_to_bgr(self) -> np.ndarray:
        assert self._bg_slow_u8 is not None
        return cv2.cvtColor(self._bg_slow_u8, cv2.COLOR_YCrCb2BGR)

    def _sync_u8_backgrounds(self) -> None:
        assert self._bg_fast is not None
        assert self._bg_slow is not None
        self._bg_fast_u8 = cv2.convertScaleAbs(self._bg_fast)
        self._bg_slow_u8 = cv2.convertScaleAbs(self._bg_slow)

    def process(
        self,
        frame_bgr: np.ndarray,
        closed_set_boxes: Sequence[BBoxXYXY] | None = None,
        freeze_background: bool = False,
        return_debug: bool = True,
    ) -> FrameResult:
        """Process one BGR frame and extract stationary non-background candidates."""
        t_start = time.perf_counter()
        self._frame_index += 1

        ycrcb_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        if not self._initialized:
            self._init_state(ycrcb_u8)

        assert self._bg_fast is not None
        assert self._bg_slow is not None
        assert self._bg_fast_u8 is not None
        assert self._bg_slow_u8 is not None
        assert self._prev_y_u8 is not None
        assert self._roi_mask_u8 is not None
        assert self._stationary_frames is not None

        cfg = self.config
        warmup_frames = max(1, int(round(cfg.warmup_seconds * cfg.fps)))
        warming_up = self._frame_index <= warmup_frames
        ry, rx = self._roi_slice_y, self._roi_slice_x
        roi_y0 = ry.start
        roi_x0 = rx.start

        # 1. Fast uint8 SIMD foreground differencing within Road ROI bounding box
        t_bg0 = time.perf_counter()
        cur_roi_u8 = ycrcb_u8[ry, rx]
        bg_slow_roi_u8 = self._bg_slow_u8[ry, rx]
        roi_sub_u8 = self._roi_mask_u8[ry, rx]

        abs_diff_roi = cv2.absdiff(cur_roi_u8, bg_slow_roi_u8)
        diff_y = abs_diff_roi[:, :, 0]
        diff_chroma = cv2.add(abs_diff_roi[:, :, 1], abs_diff_roi[:, :, 2])

        y_fg = diff_y > int(cfg.diff_thresh_slow)
        c_fg = diff_chroma > int(cfg.shadow_chroma_thresh * 1.5)
        raw_fg_sub = (y_fg | c_fg) & (roi_sub_u8 > 0)
        raw_fg_u8_sub = raw_fg_sub.astype(np.uint8) * 255
        raw_fg_count = int(cv2.countNonZero(raw_fg_u8_sub))
        raw_fg_ratio = float(raw_fg_count) / float(self._roi_area)
        t_bg1 = time.perf_counter()

        # Illumination surge circuit breaker
        surge_triggered = not warming_up and raw_fg_ratio > cfg.illumination_surge_ratio
        if surge_triggered:
            self._surge_cooldown_remaining = max(
                1, int(round(cfg.surge_cooldown_seconds * cfg.fps))
            )

        in_surge = self._surge_cooldown_remaining > 0
        if in_surge:
            self._surge_cooldown_remaining -= 1
            if not freeze_background:
                boosted_alpha = min(0.25, cfg.alpha_fast * 3.0)
                cv2.accumulateWeighted(ycrcb_u8, self._bg_fast, boosted_alpha)
                self._bg_fast_u8 = cv2.convertScaleAbs(self._bg_fast)
            self._prev_y_u8 = ycrcb_u8[:, :, 0].copy()
            total_ms = (time.perf_counter() - t_start) * 1000.0
            full_raw = None
            if return_debug:
                full_raw = np.zeros((self._height, self._width), dtype=np.uint8)
                full_raw[ry, rx] = raw_fg_u8_sub
            empty_u8 = np.zeros((self._height, self._width), dtype=np.uint8)
            return FrameResult(
                frame_index=self._frame_index,
                warming_up=warming_up,
                illumination_surge=True,
                raw_fg_ratio=raw_fg_ratio,
                candidates=[],
                raw_fg_mask=full_raw,
                clean_fg_mask=empty_u8 if return_debug else None,
                shadow_mask=empty_u8 if return_debug else None,
                stationary_mask=empty_u8 if return_debug else None,
                stationary_seconds_map=(
                    (self._stationary_frames.astype(np.float32) / max(cfg.fps, 1e-3))
                    if return_debug
                    else None
                ),
                bg_slow_bgr=self._bg_slow_to_bgr() if return_debug else None,
                bg_ms=(t_bg1 - t_bg0) * 1000.0,
                total_ms=total_ms,
            )

        # 2. Chromaticity + cached/FG-bbox-scoped Sobel dual shadow & glare suppression
        t_sh0 = time.perf_counter()
        shadow_sub_u8 = np.zeros_like(raw_fg_u8_sub)
        clean_fg_u8_sub = raw_fg_u8_sub.copy()
        bg_grad_roi = self._ensure_bg_grad_cache(force=False)
        cur_grad_patch_cache: tuple[int, int, int, int, np.ndarray] | None = None

        if cfg.use_shadow_suppression and raw_fg_count > 0:
            # Restrict Sobel and ratio math to the tight bbox of raw_fg pixels
            fx, fy, fw, fh = cv2.boundingRect(raw_fg_u8_sub)
            pad = 2
            sub_h, sub_w = raw_fg_u8_sub.shape
            px1 = max(0, fx - pad)
            py1 = max(0, fy - pad)
            px2 = min(sub_w, fx + fw + pad)
            py2 = min(sub_h, fy + fh + pad)

            cur_y_patch = cur_roi_u8[py1:py2, px1:px2, 0]
            bg_y_patch = bg_slow_roi_u8[py1:py2, px1:px2, 0]
            fg_patch = raw_fg_sub[py1:py2, px1:px2]
            chroma_patch = diff_chroma[py1:py2, px1:px2]

            cur_y_f = cur_y_patch.astype(np.float32)
            bg_y_f = bg_y_patch.astype(np.float32)
            ratio_y = cur_y_f / (bg_y_f + 1.0)
            chroma_stable = chroma_patch < cfg.shadow_chroma_thresh
            is_darker = (
                (cur_y_f < bg_y_f - 6.0)
                & (ratio_y >= cfg.shadow_val_min_ratio)
                & (ratio_y <= cfg.shadow_val_max_ratio)
            )
            is_brighter = cur_y_f > bg_y_f + 6.0

            grad_cur_patch = self._sobel_mag_scaled(cur_y_patch)
            cur_grad_patch_cache = (px1, py1, px2, py2, grad_cur_patch)
            grad_bg_patch = bg_grad_roi[py1:py2, px1:px2]
            texture_stable = np.abs(grad_cur_patch - grad_bg_patch) < (
                cfg.texture_grad_thresh
            )

            shadow_patch = (
                fg_patch & chroma_stable & texture_stable & (is_darker | is_brighter)
            )
            shadow_sub_u8[py1:py2, px1:px2] = shadow_patch.astype(np.uint8) * 255
            clean_patch = fg_patch & (~shadow_patch)
            clean_fg_u8_sub[py1:py2, px1:px2] = clean_patch.astype(np.uint8) * 255

        if cfg.morph_open_ksize > 1:
            clean_fg_u8_sub = cv2.morphologyEx(
                clean_fg_u8_sub, cv2.MORPH_OPEN, self._open_kernel
            )
        if cfg.morph_close_ksize > 1:
            clean_fg_u8_sub = cv2.morphologyEx(
                clean_fg_u8_sub, cv2.MORPH_CLOSE, self._close_kernel
            )
        clean_fg_bool_sub = clean_fg_u8_sub > 0
        t_sh1 = time.perf_counter()

        # 3. Frame-to-frame stillness + dual-rate stationary duration tracking
        t_post0 = time.perf_counter()
        cur_y_roi = cur_roi_u8[:, :, 0]
        prev_y_roi = self._prev_y_u8[ry, rx]
        frame_motion_roi = cv2.absdiff(cur_y_roi, prev_y_roi)
        diff_fast_y_roi = cv2.absdiff(cur_y_roi, self._bg_fast_u8[ry, rx, 0])

        is_still_sub = (frame_motion_roi < int(cfg.motion_thresh)) | (
            diff_fast_y_roi < int(cfg.diff_thresh_slow * 0.75)
        )
        static_fg_sub = clean_fg_bool_sub & is_still_sub

        stat_sub = self._stationary_frames[ry, rx]
        if warming_up:
            stat_sub.fill(0)
        else:
            static_u8 = static_fg_sub.astype(np.uint8) * 255
            not_static_u8 = cv2.bitwise_not(static_u8)
            cv2.subtract(
                stat_sub,
                int(max(1, round(cfg.decay_rate))),
                dst=stat_sub,
                mask=not_static_u8,
            )
            cv2.add(stat_sub, 1, dst=stat_sub, mask=static_u8)

        # Dual-rate background update with optional temporal median warmup
        if not freeze_background:
            if warming_up:
                if cfg.use_median_warmup:
                    sample_stride = max(1, warmup_frames // max(1, cfg.warmup_samples))
                    if (
                        self._frame_index % sample_stride == 0
                        or self._frame_index == warmup_frames
                    ):
                        self._warmup_buffer.append(ycrcb_u8.copy())
                    if self._frame_index == warmup_frames and self._warmup_buffer:
                        median_u8 = np.median(
                            np.stack(self._warmup_buffer, axis=0), axis=0
                        ).astype(np.uint8)
                        self._bg_slow = median_u8.astype(np.float32)
                        self._bg_fast = median_u8.astype(np.float32)
                        self._bg_slow_u8 = median_u8.copy()
                        self._bg_fast_u8 = median_u8.copy()
                        self._warmup_buffer.clear()
                        bg_grad_roi = self._ensure_bg_grad_cache(force=True)
                    else:
                        warm_alpha = max(cfg.alpha_fast, 1.0 / float(self._frame_index))
                        cv2.accumulateWeighted(ycrcb_u8, self._bg_fast, warm_alpha)
                        cv2.accumulateWeighted(ycrcb_u8, self._bg_slow, warm_alpha)
                        self._sync_u8_backgrounds()
                else:
                    warm_alpha = max(cfg.alpha_fast, 1.0 / float(self._frame_index))
                    cv2.accumulateWeighted(ycrcb_u8, self._bg_fast, warm_alpha)
                    cv2.accumulateWeighted(ycrcb_u8, self._bg_slow, warm_alpha)
                    self._sync_u8_backgrounds()
            else:
                cv2.accumulateWeighted(
                    cur_roi_u8, self._bg_fast[ry, rx], cfg.alpha_fast
                )
                bg_update_mask = cv2.bitwise_not(clean_fg_u8_sub)
                cv2.accumulateWeighted(
                    cur_roi_u8,
                    self._bg_slow[ry, rx],
                    cfg.alpha_slow,
                    mask=bg_update_mask,
                )
                self._bg_fast_u8[ry, rx] = cv2.convertScaleAbs(self._bg_fast[ry, rx])
                self._bg_slow_u8[ry, rx] = cv2.convertScaleAbs(self._bg_slow[ry, rx])

        self._prev_y_u8 = ycrcb_u8[:, :, 0].copy()

        # 4. Connected components, ghost unfreezing, closed-set IoU & backpressure
        min_frames = max(1.0, cfg.min_stationary_seconds * cfg.fps)
        stationary_sub_u8 = (stat_sub >= min_frames).astype(np.uint8) * 255
        if cfg.morph_close_ksize > 1:
            stationary_sub_u8 = cv2.morphologyEx(
                stationary_sub_u8, cv2.MORPH_CLOSE, self._close_kernel
            )

        candidates: list[StaticCandidate] = []
        dropped_by_backpressure = 0
        suppressed_by_closed_set = 0
        ghosts_unfrozen = 0
        max_area_px = int(self._roi_area * cfg.max_area_ratio)

        if not warming_up and cv2.countNonZero(stationary_sub_u8) > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                stationary_sub_u8, connectivity=8
            )
            raw_candidates: list[StaticCandidate] = []
            ghost_mask_sub: np.ndarray | None = None

            for label_id in range(1, num_labels):
                area = int(stats[label_id, cv2.CC_STAT_AREA])
                if area < cfg.min_area_px or area > max_area_px:
                    continue
                lx = int(stats[label_id, cv2.CC_STAT_LEFT])
                ly = int(stats[label_id, cv2.CC_STAT_TOP])
                w = int(stats[label_id, cv2.CC_STAT_WIDTH])
                h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
                gx1, gy1 = lx + roi_x0, ly + roi_y0
                bbox: BBoxXYXY = (gx1, gy1, gx1 + w, gy1 + h)

                if closed_set_boxes and any(
                    compute_iou_xyxy(bbox, cb) >= cfg.closed_box_iou_thresh
                    or compute_ioa_xyxy(bbox, cb) >= cfg.closed_box_ioa_thresh
                    for cb in closed_set_boxes
                ):
                    suppressed_by_closed_set += 1
                    continue

                comp_mask = labels[ly : ly + h, lx : lx + w] == label_id
                dur_frames = float(
                    np.median(stat_sub[ly : ly + h, lx : lx + w][comp_mask])
                )
                dur_sec = dur_frames / max(cfg.fps, 1e-3)

                # Edge-consistency ghost check:
                # If a vehicle parked during warmup departs, bg_slow holds strong
                # vehicle edges while the current frame reveals smooth asphalt.
                if (
                    cfg.enable_ghost_unfreeze
                    and not freeze_background
                    and dur_sec >= cfg.ghost_check_seconds
                ):
                    pad = 2
                    sub_h, sub_w = stationary_sub_u8.shape
                    cy1 = max(0, ly - pad)
                    cy2 = min(sub_h, ly + h + pad)
                    cx1 = max(0, lx - pad)
                    cx2 = min(sub_w, lx + w + pad)

                    if (
                        cur_grad_patch_cache is not None
                        and cx1 >= cur_grad_patch_cache[0]
                        and cy1 >= cur_grad_patch_cache[1]
                        and cx2 <= cur_grad_patch_cache[2]
                        and cy2 <= cur_grad_patch_cache[3]
                    ):
                        px1, py1 = cur_grad_patch_cache[0], cur_grad_patch_cache[1]
                        c_grad = cur_grad_patch_cache[4][
                            cy1 - py1 : cy2 - py1, cx1 - px1 : cx2 - px1
                        ]
                    else:
                        c_grad = self._sobel_mag_scaled(cur_y_roi[cy1:cy2, cx1:cx2])
                    b_grad = bg_grad_roi[cy1:cy2, cx1:cx2]

                    mean_bg_g = float(np.mean(b_grad))
                    mean_cur_g = float(np.mean(c_grad))
                    if (
                        mean_bg_g >= cfg.ghost_min_bg_grad
                        and mean_cur_g < mean_bg_g * cfg.ghost_edge_ratio
                    ):
                        ghosts_unfrozen += 1
                        if ghost_mask_sub is None:
                            ghost_mask_sub = np.zeros_like(stationary_sub_u8)
                        ghost_mask_sub[cy1:cy2, cx1:cx2] = 255
                        stat_sub[ly : ly + h, lx : lx + w][comp_mask] = 0
                        stationary_sub_u8[ly : ly + h, lx : lx + w][comp_mask] = 0
                        continue

                ys, xs = np.nonzero(comp_mask)
                max_local_y = int(ys.max())
                bottom_xs = xs[ys == max_local_y]
                ground_xy = (
                    float(gx1) + float(np.mean(bottom_xs)),
                    float(gy1 + max_local_y),
                )

                raw_candidates.append(
                    StaticCandidate(
                        candidate_id=label_id,
                        bbox_xyxy=bbox,
                        area_px=area,
                        stationary_seconds=dur_sec,
                        ground_point_xy=ground_xy,
                        mask=comp_mask,
                    )
                )

            if ghost_mask_sub is not None:
                cv2.accumulateWeighted(
                    cur_roi_u8,
                    self._bg_slow[ry, rx],
                    cfg.ghost_unfreeze_alpha,
                    mask=ghost_mask_sub,
                )
                cv2.accumulateWeighted(
                    cur_roi_u8,
                    self._bg_fast[ry, rx],
                    cfg.ghost_unfreeze_alpha,
                    mask=ghost_mask_sub,
                )
                self._bg_slow_u8[ry, rx] = cv2.convertScaleAbs(self._bg_slow[ry, rx])
                self._bg_fast_u8[ry, rx] = cv2.convertScaleAbs(self._bg_fast[ry, rx])
                self._ensure_bg_grad_cache(force=True)

            raw_candidates.sort(
                key=lambda c: c.area_px * c.stationary_seconds,
                reverse=True,
            )
            if len(raw_candidates) > cfg.max_candidates_per_frame:
                dropped_by_backpressure = (
                    len(raw_candidates) - cfg.max_candidates_per_frame
                )
                candidates = raw_candidates[: cfg.max_candidates_per_frame]
            else:
                candidates = raw_candidates

        t_post1 = time.perf_counter()
        total_ms = (t_post1 - t_start) * 1000.0

        full_raw = None
        full_clean = None
        full_shadow = None
        full_stat = None
        if return_debug:
            full_raw = np.zeros((self._height, self._width), dtype=np.uint8)
            full_clean = np.zeros((self._height, self._width), dtype=np.uint8)
            full_shadow = np.zeros((self._height, self._width), dtype=np.uint8)
            full_stat = np.zeros((self._height, self._width), dtype=np.uint8)
            full_raw[ry, rx] = raw_fg_u8_sub
            full_clean[ry, rx] = clean_fg_u8_sub
            full_shadow[ry, rx] = shadow_sub_u8
            full_stat[ry, rx] = stationary_sub_u8

        return FrameResult(
            frame_index=self._frame_index,
            warming_up=warming_up,
            illumination_surge=False,
            raw_fg_ratio=raw_fg_ratio,
            candidates=candidates,
            dropped_by_backpressure=dropped_by_backpressure,
            suppressed_by_closed_set=suppressed_by_closed_set,
            ghosts_unfrozen=ghosts_unfrozen,
            raw_fg_mask=full_raw,
            clean_fg_mask=full_clean,
            shadow_mask=full_shadow,
            stationary_mask=full_stat,
            stationary_seconds_map=(
                (self._stationary_frames.astype(np.float32) / max(cfg.fps, 1e-3))
                if return_debug
                else None
            ),
            bg_slow_bgr=self._bg_slow_to_bgr() if return_debug else None,
            bg_ms=(t_bg1 - t_bg0) * 1000.0,
            shadow_ms=(t_sh1 - t_sh0) * 1000.0,
            post_ms=(t_post1 - t_post0) * 1000.0,
            total_ms=total_ms,
        )
