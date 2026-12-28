"""Unit tests for L1 SigLIP + DINOv2 semantic prototype filtering utilities."""

from __future__ import annotations

import numpy as np

from src.perception.l1_semantic_filter import (
    L1FilterConfig,
    classify_l1_scores,
    crop_expanded_roi,
    sample_road_background_patches,
)


def test_classify_l1_scores_three_way_routing() -> None:
    """Verify POSITIVE, GRAY_ZONE, and REJECTED_BG dual-threshold boundaries."""
    cfg = L1FilterConfig(
        tau_high=0.20,
        tau_low=0.0,
        s_neg_reject=0.80,
        s_neg_pos_max=0.72,
    )

    # Strong positive prompt margin and low negative prototype similarity -> POSITIVE
    assert classify_l1_scores(delta_s_txt=0.35, s_neg=0.55, cfg=cfg) == "POSITIVE"

    # Negative prompt wins -> REJECTED_BG
    assert classify_l1_scores(delta_s_txt=-0.10, s_neg=0.40, cfg=cfg) == "REJECTED_BG"

    # High similarity to road/marking negative prototype -> REJECTED_BG
    assert classify_l1_scores(delta_s_txt=0.40, s_neg=0.83, cfg=cfg) == "REJECTED_BG"

    # Intermediate text margin or moderate negative similarity -> GRAY_ZONE
    assert classify_l1_scores(delta_s_txt=0.10, s_neg=0.60, cfg=cfg) == "GRAY_ZONE"
    assert classify_l1_scores(delta_s_txt=0.30, s_neg=0.75, cfg=cfg) == "GRAY_ZONE"


def test_crop_expanded_roi_preserves_bounds_and_min_size() -> None:
    """Expanded crop must clip cleanly to image bounds and respect min_crop_size."""
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    # Tiny 12x10 box near top-left corner
    crop = crop_expanded_roi(img, (2, 2, 14, 12), expand_scale=1.75, min_crop_size=48)
    assert crop.shape[0] >= 24
    assert crop.shape[1] >= 24
    assert crop.shape[0] <= 180 and crop.shape[1] <= 320

    # Centered 40x40 box expanded 1.75x -> ~70x70
    crop_mid = crop_expanded_roi(
        img, (140, 70, 180, 110), expand_scale=1.75, min_crop_size=48
    )
    assert 68 <= crop_mid.shape[0] <= 72
    assert 68 <= crop_mid.shape[1] <= 72


def test_sample_road_background_patches_inside_roi() -> None:
    """Road prototype sampling only extracts patches mostly covered by Road ROI."""
    bg = np.full((360, 640, 3), 110, dtype=np.uint8)
    roi = np.zeros((360, 640), dtype=bool)
    roi[100:340, 120:520] = True

    patches = sample_road_background_patches(
        bg, roi_mask=roi, max_patches=12, patch_size=64
    )
    assert 4 <= len(patches) <= 12
    for patch in patches:
        assert patch.ndim == 3 and patch.shape[2] == 3
        assert patch.shape[0] >= 32 and patch.shape[1] >= 32
