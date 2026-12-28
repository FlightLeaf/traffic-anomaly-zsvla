"""Unit tests for L2 VLM arbiter utilities (composite view, JSON parser, cache)."""

from __future__ import annotations

import numpy as np

from src.perception.l2_vlm_arbiter import (
    L2Verdict,
    SpatialArbiterCache,
    build_arbiter_composite_image,
    parse_vlm_json_response,
)


def test_parse_vlm_json_response_valid_and_fenced() -> None:
    """Valid raw JSON and markdown-fenced JSON should parse accurately."""
    raw = (
        '```json\n{"is_debris": false, "category": "empty_road_or_marking", '
        '"confidence": 0.94, "reason": "white dashed lane line on asphalt"}\n```'
    )
    verdict = parse_vlm_json_response(raw)
    assert verdict.parse_ok is True
    assert verdict.is_debris is False
    assert verdict.category == "empty_road_or_marking"
    assert verdict.confidence == 0.94

    raw_debris = (
        '{"is_debris": true, "category": "cardboard_box", '
        '"confidence": 0.88, "reason": "brown carton on lane"}'
    )
    verdict2 = parse_vlm_json_response(raw_debris)
    assert verdict2.parse_ok is True
    assert verdict2.is_debris is True
    assert verdict2.category == "cardboard_box"


def test_parse_vlm_json_response_malformed_safe_fallback() -> None:
    """Malformed VLM output should fail safe without raising."""
    verdict = parse_vlm_json_response("Not valid json at all")
    assert verdict.parse_ok is False
    assert verdict.is_debris is False
    assert verdict.confidence == 0.0


def test_spatial_arbiter_cache_hit_and_cooldown_expiry() -> None:
    """Nearby gray-zone candidates reuse cached verdict until cooldown expires."""
    cache = SpatialArbiterCache(cooldown_frames=20, iou_thresh=0.45)
    v = L2Verdict(
        is_debris=False,
        category="empty_road_or_marking",
        confidence=0.91,
        reason="asphalt",
    )
    cache.update((100, 100, 140, 140), frame_index=10, verdict=v)

    # Overlapping box within cooldown window -> cache HIT
    hit = cache.lookup((102, 101, 141, 140), frame_index=25)
    assert hit is not None
    assert hit.from_cache is True
    assert hit.category == "empty_road_or_marking"

    # Non-overlapping box -> cache MISS
    assert cache.lookup((250, 250, 290, 290), frame_index=25) is None

    # Expired cooldown window -> cache MISS
    assert cache.lookup((100, 100, 140, 140), frame_index=35) is None


def test_build_arbiter_composite_image_shape() -> None:
    """Composite side-by-side image has expected (panel, 2*panel+4, 3) shape."""
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    comp = build_arbiter_composite_image(frame, (200, 120, 240, 160), panel_size=280)
    assert comp.shape == (280, 564, 3)
    assert comp.dtype == np.uint8
