"""Unit tests for automatic two-level road mask builder and pixel-mask ROI."""

from __future__ import annotations

import numpy as np

from src.perception.dual_rate_bg import DualRateBackgroundSubtractor, DualRateConfig
from src.perception.road_mask_builder import (
    RoadMaskConfig,
    accumulate_ground_contact_heatmap,
    estimate_effective_y_cutoff,
    fuse_two_level_road_masks,
    mask_to_normalized_polygon,
    sample_sam_prompts_from_heatmap,
)


def test_fuse_two_level_masks_rejects_offroad_parking_and_applies_depth_cutoff() -> (
    None
):
    """Disconnected off-road concrete without traffic must be excluded from Level-1."""
    h, w = 200, 300
    seg_mask = np.zeros((h, w), dtype=np.uint8)
    # Main drivable road region (y=20..195, x=60..200)
    seg_mask[20:195, 60:200] = 255
    # Disconnected off-road gray parking lot (y=40..160, x=230..290)
    seg_mask[40:160, 230:290] = 255

    # Simulate motor-vehicle traffic inside main road, growing wider near bottom
    per_frame_boxes = []
    for _ in range(10):
        per_frame_boxes.append(
            [
                (100, 25, 125, 45),  # far car: width 25px (< 52px cutoff)
                (90, 90, 155, 140),  # mid car: width 65px (>= 52px)
                (80, 130, 170, 190),  # near car: width 90px (>= 52px)
            ]
        )

    heatmap, scale_samples = accumulate_ground_contact_heatmap(
        h, w, per_frame_boxes, ground_strip_ratio=0.25
    )
    cfg = RoadMaskConfig(
        traffic_min_hits=2.0,
        core_traffic_min_hits=5.0,
        min_component_traffic_px=50,
        min_car_width_px=52.0,
    )
    res = fuse_two_level_road_masks(
        seg_road_mask_u8=seg_mask,
        heatmap=heatmap,
        scale_samples=scale_samples,
        config=cfg,
        backend="oneformer",
    )

    # Off-road parking lot must be excluded in both Level-1 and Level-2
    assert int(np.count_nonzero(res.full_road_mask[40:160, 230:290])) == 0
    assert int(np.count_nonzero(res.effective_debris_mask[40:160, 230:290])) == 0

    # Level-1 keeps far road (y=25..45); Level-2 crops above perspective cutoff
    assert int(np.count_nonzero(res.full_road_mask[25:45, 90:150])) > 0
    assert res.effective_y_cutoff >= 80
    assert (
        int(np.count_nonzero(res.effective_debris_mask[0 : res.effective_y_cutoff]))
        == 0
    )
    assert int(np.count_nonzero(res.effective_debris_mask[140:190, 90:160])) > 0

    poly = mask_to_normalized_polygon(res.effective_debris_mask)
    assert len(poly) >= 4


def test_sample_sam_prompts_from_heatmap_returns_pos_and_neg() -> None:
    """Auto-prompt sampler should yield both positive road and negative off-road pts."""
    heatmap = np.zeros((200, 300), dtype=np.float32)
    heatmap[80:180, 80:200] = 12.0
    prompts = sample_sam_prompts_from_heatmap(
        heatmap, num_pos=6, num_neg=4, min_pos_hits=3.0
    )
    pos = [p for p in prompts if p[2] == 1]
    neg = [p for p in prompts if p[2] == 0]
    assert len(pos) >= 2
    assert len(neg) >= 2
    for px, py, _ in pos:
        assert 70 <= px <= 210 and 70 <= py <= 190


def test_estimate_effective_y_cutoff_manual_override() -> None:
    """Manual effective_y_min_norm must override perspective width estimation."""
    assert (
        estimate_effective_y_cutoff(
            720, [], min_car_width_px=52.0, manual_y_min_norm=0.3
        )
        == 216
    )


def test_dual_rate_bg_accepts_pixel_level_roi_mask_png() -> None:
    """DualRateBackgroundSubtractor should honor external pixel-level uint8 ROI mask."""
    roi_mask = np.zeros((180, 320), dtype=np.uint8)
    roi_mask[40:160, 100:260] = 255

    cfg = DualRateConfig(
        fps=10.0,
        warmup_seconds=0.5,
        min_stationary_seconds=0.8,
        min_area_px=150,
    )
    sub = DualRateBackgroundSubtractor(cfg, roi_mask_u8=roi_mask)
    rng = np.random.default_rng(7)
    road = np.clip(120 + rng.integers(-5, 6, size=(180, 320, 1)), 0, 255).astype(
        np.uint8
    )
    road = np.repeat(road, 3, axis=2)

    for _ in range(7):
        sub.process(road, return_debug=False)

    # Drop one object outside pixel mask (x=15..45) and one inside (x=150..180)
    scene = road.copy()
    scene[80:110, 15:45] = (40, 170, 220)
    scene[80:110, 150:180] = (40, 170, 220)

    last = None
    for _ in range(18):
        last = sub.process(scene, return_debug=False)

    assert last is not None
    assert len(last.candidates) == 1
    assert last.candidates[0].bbox_xyxy[0] >= 140
