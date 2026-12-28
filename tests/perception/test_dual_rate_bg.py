"""Unit tests for dual-rate background subtraction coarse screening."""

from __future__ import annotations

import numpy as np

from src.perception.dual_rate_bg import (
    DualRateBackgroundSubtractor,
    DualRateConfig,
)


def _make_road_frame(height: int = 180, width: int = 320) -> np.ndarray:
    """Create a deterministic asphalt-like BGR road background."""
    rng = np.random.default_rng(42)
    base = np.full((height, width, 3), 120, dtype=np.int16)
    noise = rng.integers(-6, 7, size=(height, width, 1), dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_stationary_debris_detected_without_absorption() -> None:
    """A newly dropped static object should be detected and remain unabsorbed."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=1.0,
        min_area_px=150,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame()

    for _ in range(8):
        res = sub.process(road, return_debug=False)
        assert res.candidates == []

    # Drop a cardboard-colored box (30x30 = 900 px) onto the road
    debris_frame = road.copy()
    debris_frame[80:110, 140:170] = (50, 140, 210)

    # Stay static for 2.5 seconds (25 frames): must trigger and NOT be absorbed
    last_res = None
    for _ in range(25):
        last_res = sub.process(debris_frame, return_debug=False)

    assert last_res is not None
    assert len(last_res.candidates) == 1
    cand = last_res.candidates[0]
    assert cand.area_px >= 600
    assert cand.stationary_seconds >= 1.5
    # Ground contact point should lie near the bottom edge y=109
    assert 105.0 <= cand.ground_point_xy[1] <= 112.0


def test_moving_vehicle_not_flagged_as_stationary() -> None:
    """A continuously moving vehicle should not trigger static debris candidates."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=1.0,
        min_area_px=150,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame()

    for _ in range(8):
        sub.process(road, return_debug=False)

    for step in range(25):
        frame = road.copy()
        x = 10 + step * 10
        frame[60:95, x : x + 30] = (20, 40, 220)
        res = sub.process(frame, return_debug=False)
        assert res.candidates == []


def test_chromaticity_shadow_suppressed() -> None:
    """Pure brightness darkening preserving chromaticity & texture is suppressed."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=1.0,
        min_area_px=150,
        use_shadow_suppression=True,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame()

    for _ in range(8):
        sub.process(road, return_debug=False)

    shadow_frame = road.copy()
    # Multiply patch brightness by 0.65 (classic cast shadow on gray asphalt)
    shadow_frame[60:110, 100:160] = (
        shadow_frame[60:110, 100:160].astype(np.float32) * 0.65
    ).astype(np.uint8)

    for _ in range(20):
        res = sub.process(shadow_frame, return_debug=True)
    assert res.candidates == []
    assert res.shadow_mask is not None
    assert int(np.count_nonzero(res.shadow_mask)) > 1000


def test_closed_set_box_subtraction_filters_stopped_vehicle() -> None:
    """Candidates overlapping closed-set vehicle boxes (IoU >= 0.15) are excluded."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=0.8,
        min_area_px=150,
        closed_box_iou_thresh=0.15,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame()

    for _ in range(8):
        sub.process(road, return_debug=False)

    stopped_car = road.copy()
    stopped_car[70:120, 120:180] = (180, 50, 40)
    car_box = (118, 68, 182, 122)

    for _ in range(15):
        res = sub.process(
            stopped_car,
            closed_set_boxes=[car_box],
            return_debug=False,
        )
    assert res.candidates == []


def test_illumination_surge_circuit_breaker() -> None:
    """Global lighting surge covering >35% of Road ROI triggers cooldown protection."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=1.0,
        illumination_surge_ratio=0.35,
        surge_cooldown_seconds=1.0,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame()

    for _ in range(8):
        sub.process(road, return_debug=False)

    bright_flash = np.clip(road.astype(np.int16) + 60, 0, 255).astype(np.uint8)
    res = sub.process(bright_flash, return_debug=False)
    assert res.illumination_surge is True
    assert res.raw_fg_ratio > 0.35
    assert res.candidates == []


def test_warmup_ghost_unfrozen_when_vehicle_departs() -> None:
    """A vehicle parked during warmup should be unfrozen after it leaves."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=0.8,
        ghost_check_seconds=1.2,
        ghost_min_bg_grad=10.0,
        ghost_edge_ratio=0.6,
        ghost_unfreeze_alpha=1.0,
        min_area_px=150,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame()

    # Textured parked bus present throughout the entire warmup
    parked_bus = road.copy()
    parked_bus[60:110, 120:170] = (30, 190, 230)
    parked_bus[70:85, 125:165] = (40, 40, 40)
    parked_bus[90:105, 130:160] = (230, 230, 230)
    for _ in range(6):
        sub.process(parked_bus, return_debug=False)

    # Bus departs, revealing smooth empty asphalt
    unfrozen_total = 0
    last_res = None
    for _ in range(35):
        last_res = sub.process(road, return_debug=False)
        unfrozen_total += last_res.ghosts_unfrozen

    assert unfrozen_total >= 1
    assert last_res is not None
    assert last_res.candidates == []


def test_roi_mask_excludes_outside_candidates() -> None:
    """Static objects placed outside the configured Road ROI must be ignored."""
    roi_poly = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.90], [0.25, 0.90]]
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=0.8,
        min_area_px=150,
    )
    sub = DualRateBackgroundSubtractor(cfg, roi_polygon_norm=roi_poly)
    road = _make_road_frame(height=180, width=320)

    for _ in range(8):
        sub.process(road, return_debug=False)

    # Place a stationary object strictly outside ROI (far left x=10..40)
    outside_obj = road.copy()
    outside_obj[70:110, 10:45] = (40, 180, 220)
    for _ in range(20):
        res = sub.process(outside_obj, return_debug=False)
    assert res.candidates == []


def test_closed_set_box_ioa_suppresses_fragmented_stopped_vehicle() -> None:
    """Small foreground fragments inside a larger car box are filtered via IoA."""
    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=0.8,
        min_area_px=150,
        closed_box_iou_thresh=0.15,
        closed_box_ioa_thresh=0.50,
    )
    sub = DualRateBackgroundSubtractor(cfg)
    road = _make_road_frame(height=240, width=320)

    for _ in range(8):
        sub.process(road, return_debug=False)

    # A 20x20 fragment (area 400) inside a large 120x100 car box (IoU ~ 0.03 < 0.15,
    # but IoA = 1.0 >= 0.50), plus a real debris box outside the car box.
    scene = road.copy()
    scene[80:100, 100:120] = (200, 60, 40)
    scene[160:185, 230:255] = (50, 160, 210)
    large_car_box = (60, 50, 180, 150)

    last_res = None
    for _ in range(16):
        last_res = sub.process(
            scene,
            closed_set_boxes=[large_car_box],
            return_debug=False,
        )

    assert last_res is not None
    assert last_res.suppressed_by_closed_set >= 1
    assert len(last_res.candidates) == 1
    # Surviving candidate must be the external debris box around x=230..255
    assert last_res.candidates[0].bbox_xyxy[0] >= 220
