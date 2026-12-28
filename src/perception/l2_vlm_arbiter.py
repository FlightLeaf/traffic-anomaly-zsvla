"""L2 gray-zone VLM semantic arbiter (Qwen2.5-VL-3B-Instruct, Apache-2.0).

Implements the L2 asynchronous/cached strong semantic arbitration stage from
Research Content 1:
1. Builds a dual-view side-by-side image (expanded target crop + local road
   context with red candidate box) resized to bounded token budget.
2. Injects geometric and temporal priors (stationary duration, area, ROI position,
   L1 scores) into a strict JSON-output prompt.
3. Applies spatial-IoU cooldown caching so a persistent stationary candidate only
   triggers VLM inference once per cooldown window instead of every frame.
4. Uses native BF16/FP16 inference without heavy quantization dependencies and
   deterministically releases GPU VRAM on close().
"""

from __future__ import annotations

import gc
import json
import re
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .dual_rate_bg import BBoxXYXY, compute_iou_xyxy
from .l1_semantic_filter import L1CandidateResult, crop_expanded_roi

ALLOWED_CATEGORIES: tuple[str, ...] = (
    "cardboard_box",
    "fallen_branch",
    "fallen_rock",
    "other_debris",
    "special_vehicle",
    "normal_vehicle",
    "shadow_or_glare",
    "empty_road_or_marking",
)

DEBRIS_CATEGORIES: frozenset[str] = frozenset(
    {
        "cardboard_box",
        "fallen_branch",
        "fallen_rock",
        "other_debris",
        "special_vehicle",
    }
)


@dataclass(slots=True)
class L2ArbiterConfig:
    """Configuration for L2 Qwen2.5-VL gray-zone arbitration."""

    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    fps: float = 12.0
    cooldown_seconds: float = 4.0
    cache_iou_thresh: float = 0.45
    panel_size: int = 280
    crop_expand_scale: float = 1.75
    context_expand_scale: float = 4.2
    max_new_tokens: int = 96
    use_bf16: bool = True


@dataclass(slots=True)
class L2Verdict:
    """Structured semantic arbitration verdict from L2 VLM."""

    is_debris: bool
    category: str
    confidence: float
    reason: str
    from_cache: bool = False
    parse_ok: bool = True
    latency_ms: float = 0.0
    raw_text: str = ""


@dataclass(slots=True)
class _CacheEntry:
    bbox_xyxy: BBoxXYXY
    last_frame_index: int
    verdict: L2Verdict


def build_arbiter_composite_image(
    frame_bgr: np.ndarray,
    bbox_xyxy: BBoxXYXY,
    panel_size: int = 280,
    crop_expand_scale: float = 1.75,
    context_expand_scale: float = 4.2,
) -> np.ndarray:
    """Create a side-by-side BGR image: [Left: zoomed crop | Right: boxed context]."""
    crop = crop_expanded_roi(
        frame_bgr,
        bbox_xyxy,
        expand_scale=crop_expand_scale,
        min_crop_size=64,
    )
    left = cv2.resize(crop, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR)

    # Draw candidate red box on a copy before cropping wider context
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    annotated = frame_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
    ctx = crop_expanded_roi(
        annotated,
        bbox_xyxy,
        expand_scale=context_expand_scale,
        min_crop_size=min(220, min(h, w)),
    )
    right = cv2.resize(ctx, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR)

    # Add thin divider and concise panel titles
    cv2.rectangle(left, (0, 0), (panel_size, 22), (20, 20, 20), -1)
    cv2.putText(
        left,
        "Target Zoom",
        (6, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(right, (0, 0), (panel_size, 22), (20, 20, 20), -1)
    cv2.putText(
        right,
        "Road Context (Red Box)",
        (6, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    divider = np.full((panel_size, 4, 3), 240, dtype=np.uint8)
    return np.hstack([left, divider, right])


def build_arbiter_prompt(
    l1_result: L1CandidateResult,
    frame_shape: tuple[int, int],
) -> str:
    """Build structured JSON prompt injecting geometric and temporal priors."""
    h, w = frame_shape
    cand = l1_result.candidate
    x1, y1, x2, y2 = cand.bbox_xyxy
    cx_norm = 0.5 * (x1 + x2) / max(1.0, float(w))
    cy_norm = 0.5 * (y1 + y2) / max(1.0, float(h))
    cats = ", ".join(ALLOWED_CATEGORIES)
    return (
        "You are a traffic road anomaly inspector reviewing a static candidate "
        "marked by the red box on the right panel (zoomed on the left panel).\n"
        f"Priors: stationary_duration={cand.stationary_seconds:.1f}s, "
        f"area_px={cand.area_px}, center_norm=({cx_norm:.2f}, {cy_norm:.2f}), "
        f"l1_delta_txt={l1_result.delta_s_txt:+.2f}, l1_s_neg={l1_result.s_neg:.2f}.\n"
        "Determine whether the red box actually contains dropped road debris or a "
        "special vehicle, OR whether it is merely empty asphalt, painted lane "
        "markings, crosswalk stripes, a shadow, glare, or a normal vehicle.\n"
        f"Allowed category values: [{cats}].\n"
        "Respond ONLY with a single compact JSON object with keys: "
        '{"is_debris": true/false, "category": "...", '
        '"confidence": 0.0-1.0, "reason": "short phrase"}.'
    )


def parse_vlm_json_response(raw_text: str) -> L2Verdict:
    """Parse structured JSON from VLM output with safe fallback."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    candidate_json = match.group(0) if match else cleaned
    try:
        data = json.loads(candidate_json)
        if not isinstance(data, dict):
            raise ValueError("JSON root is not an object")
        category = str(data.get("category", "empty_road_or_marking")).strip().lower()
        if category not in ALLOWED_CATEGORIES:
            category = (
                "other_debris" if data.get("is_debris") else "empty_road_or_marking"
            )
        is_debris = bool(data.get("is_debris", category in DEBRIS_CATEGORIES))
        if category in {"empty_road_or_marking", "shadow_or_glare", "normal_vehicle"}:
            is_debris = False
        conf = float(np.clip(float(data.get("confidence", 0.5)), 0.0, 1.0))
        reason = str(data.get("reason", "")).strip()[:120]
        return L2Verdict(
            is_debris=is_debris,
            category=category,
            confidence=round(conf, 3),
            reason=reason,
            parse_ok=True,
            raw_text=raw_text[:240],
        )
    except Exception:
        return L2Verdict(
            is_debris=False,
            category="empty_road_or_marking",
            confidence=0.0,
            reason="parse_fallback",
            parse_ok=False,
            raw_text=raw_text[:240],
        )


class SpatialArbiterCache:
    """Spatial-IoU cooldown cache preventing redundant per-frame VLM calls."""

    def __init__(self, cooldown_frames: int = 48, iou_thresh: float = 0.45) -> None:
        self.cooldown_frames = max(1, cooldown_frames)
        self.iou_thresh = iou_thresh
        self._entries: list[_CacheEntry] = []

    def lookup(self, bbox_xyxy: BBoxXYXY, frame_index: int) -> L2Verdict | None:
        """Return a cached verdict if a matching bbox was arbitrated recently."""
        self._prune(frame_index)
        for entry in self._entries:
            if compute_iou_xyxy(bbox_xyxy, entry.bbox_xyxy) >= self.iou_thresh:
                entry.bbox_xyxy = bbox_xyxy
                return L2Verdict(
                    is_debris=entry.verdict.is_debris,
                    category=entry.verdict.category,
                    confidence=entry.verdict.confidence,
                    reason=entry.verdict.reason,
                    from_cache=True,
                    parse_ok=entry.verdict.parse_ok,
                    latency_ms=0.0,
                    raw_text=entry.verdict.raw_text,
                )
        return None

    def update(
        self,
        bbox_xyxy: BBoxXYXY,
        frame_index: int,
        verdict: L2Verdict,
    ) -> None:
        """Store or refresh a verdict entry for `bbox_xyxy`."""
        self._prune(frame_index)
        for entry in self._entries:
            if compute_iou_xyxy(bbox_xyxy, entry.bbox_xyxy) >= self.iou_thresh:
                entry.bbox_xyxy = bbox_xyxy
                entry.last_frame_index = frame_index
                entry.verdict = verdict
                return
        self._entries.append(
            _CacheEntry(
                bbox_xyxy=bbox_xyxy,
                last_frame_index=frame_index,
                verdict=verdict,
            )
        )

    def _prune(self, frame_index: int) -> None:
        self._entries = [
            e
            for e in self._entries
            if (frame_index - e.last_frame_index) <= self.cooldown_frames
        ]


class L2VLMArbiter:
    """Qwen2.5-VL-3B-Instruct gray-zone arbiter with spatial cooldown caching."""

    def __init__(
        self,
        config: L2ArbiterConfig | None = None,
        device: str = "auto",
    ) -> None:
        self.config = config or L2ArbiterConfig()

        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self._torch = torch
        self._pil_image = Image

        if device == "auto":
            self._device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
        else:
            parsed = torch.device(device)
            if parsed.type == "cuda" and parsed.index is None:
                parsed = torch.device("cuda:0")
            self._device = parsed

        self._is_cuda = self._device.type == "cuda"
        if self._is_cuda:
            if self.config.use_bf16 and torch.cuda.is_bf16_supported():
                self._dtype = torch.bfloat16
            else:
                self._dtype = torch.float16
        else:
            self._dtype = torch.float32

        self._processor = AutoProcessor.from_pretrained(self.config.model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.config.model_id,
            dtype=self._dtype,
        )
        self._model.eval()
        self._model.to(self._device)

        cooldown_frames = max(
            1, int(round(self.config.cooldown_seconds * self.config.fps))
        )
        self._cache = SpatialArbiterCache(
            cooldown_frames=cooldown_frames,
            iou_thresh=self.config.cache_iou_thresh,
        )

    @property
    def dtype_name(self) -> str:
        return str(self._dtype).replace("torch.", "")

    def __enter__(self) -> L2VLMArbiter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def arbitrate(
        self,
        frame_bgr: np.ndarray,
        l1_result: L1CandidateResult,
        frame_index: int,
    ) -> L2Verdict:
        """Arbitrate a single GRAY_ZONE candidate (with spatial cooldown cache)."""
        bbox = l1_result.candidate.bbox_xyxy
        cached = self._cache.lookup(bbox, frame_index)
        if cached is not None:
            return cached

        torch = self._torch
        t0 = time.perf_counter()

        composite_bgr = build_arbiter_composite_image(
            frame_bgr,
            bbox,
            panel_size=self.config.panel_size,
            crop_expand_scale=self.config.crop_expand_scale,
            context_expand_scale=self.config.context_expand_scale,
        )
        composite_rgb = cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB)
        pil_img = self._pil_image.fromarray(composite_rgb)

        prompt_text = build_arbiter_prompt(l1_result, frame_bgr.shape[:2])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[chat_text],
            images=[pil_img],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
            )

        in_len = inputs["input_ids"].shape[1]
        trimmed = generated_ids[:, in_len:]
        decoded = self._processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        if self._is_cuda:
            torch.cuda.synchronize(self._device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        verdict = parse_vlm_json_response(decoded)
        verdict.from_cache = False
        verdict.latency_ms = round(elapsed_ms, 2)
        self._cache.update(bbox, frame_index, verdict)
        return verdict

    def close(self) -> None:
        """Explicitly release Qwen2.5-VL weights and cached CUDA memory."""
        torch = self._torch
        for attr in ("_model", "_processor"):
            if hasattr(self, attr) and getattr(self, attr) is not None:
                setattr(self, attr, None)
        gc.collect()
        if self._is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
