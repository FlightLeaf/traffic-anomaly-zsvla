"""L1 visual-semantic prototype filter (SigLIP + DINOv2, Apache-2.0).

Implements the L1 fast semantic screening stage from Research Content 1:
1. Scale-adaptive context expansion crop (default 1.75x) around static candidates.
2. SigLIP image-text competitive scoring (`delta_s_txt = max(pos) - max(neg)`) with
   text prompts pre-encoded once at startup (zero text-encoder runtime overhead).
3. DINOv2 cosine similarity (`s_neg`) against a zero-annotation negative prototype
   bank automatically seeded from clean Road ROI background patches after warmup.
4. Three-way routing: POSITIVE, GRAY_ZONE (for L2 VLM), or REJECTED_BG.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Literal, Sequence

import cv2
import numpy as np

from .dual_rate_bg import BBoxXYXY, StaticCandidate

L1Decision = Literal["POSITIVE", "GRAY_ZONE", "REJECTED_BG"]

DEFAULT_POSITIVE_PROMPTS: tuple[str, ...] = (
    "a photo of a cardboard box or carton dropped on an asphalt road",
    "a photo of fallen tree branches or wooden planks lying on a road",
    "a photo of fallen rocks, stones, or debris on an asphalt road",
    "a photo of a plastic bag, woven sack, or rubber tire lying on a road",
    "a photo of road debris or an obstacle dropped on a traffic lane",
)

DEFAULT_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a photo of an empty gray asphalt road surface",
    "a photo of white or yellow painted road lane markings and crosswalk stripes",
    "a photo of a dark shadow cast on an asphalt road",
    "a photo of a manhole cover, water puddle, or asphalt patch on a road",
    "a photo of a normal car, truck, or vehicle on a road",
)


@dataclass(slots=True)
class L1FilterConfig:
    """Thresholds and model configuration for L1 SigLIP + DINOv2 screening."""

    siglip_model_id: str = "google/siglip-base-patch16-224"
    dinov2_model_id: str = "facebook/dinov2-small"
    expand_scale: float = 1.75
    min_crop_size: int = 48
    tau_high: float = 0.20
    tau_low: float = 0.0
    s_neg_reject: float = 0.80
    s_neg_pos_max: float = 0.72
    road_prototype_samples: int = 20
    use_fp16: bool = True


@dataclass(slots=True)
class L1CandidateResult:
    """L1 semantic screening verdict for a single static candidate."""

    candidate: StaticCandidate
    decision: L1Decision
    pos_score: float
    neg_score: float
    delta_s_txt: float
    s_neg: float
    top_prompt: str


def crop_expanded_roi(
    frame_bgr: np.ndarray,
    bbox_xyxy: BBoxXYXY,
    expand_scale: float = 1.75,
    min_crop_size: int = 48,
) -> np.ndarray:
    """Crop candidate ROI expanded by `expand_scale` to preserve road context."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(float(x2 - x1) * expand_scale, float(min_crop_size))
    bh = max(float(y2 - y1) * expand_scale, float(min_crop_size))

    nx1 = max(0, int(round(cx - 0.5 * bw)))
    ny1 = max(0, int(round(cy - 0.5 * bh)))
    nx2 = min(w, int(round(cx + 0.5 * bw)))
    ny2 = min(h, int(round(cy + 0.5 * bh)))
    if nx2 <= nx1:
        nx2 = min(w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(h, ny1 + 1)
    return frame_bgr[ny1:ny2, nx1:nx2]


def sample_road_background_patches(
    bg_bgr: np.ndarray,
    roi_mask: np.ndarray | None,
    max_patches: int = 20,
    patch_size: int = 96,
) -> list[np.ndarray]:
    """Deterministically sample clean road/lane-marking patches inside Road ROI."""
    h, w = bg_bgr.shape[:2]
    if roi_mask is None:
        mask = np.ones((h, w), dtype=bool)
    else:
        mask = roi_mask.astype(bool)

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    half = max(16, patch_size // 2)

    grid_rows = 4
    grid_cols = max(4, int(np.ceil(max_patches / grid_rows)) + 1)
    row_centers = np.linspace(y_min + half, max(y_min + half, y_max - half), grid_rows)
    col_centers = np.linspace(x_min + half, max(x_min + half, x_max - half), grid_cols)

    patches: list[np.ndarray] = []
    for cy_f in row_centers:
        for cx_f in col_centers:
            cy, cx = int(round(cy_f)), int(round(cx_f))
            if not (0 <= cy < h and 0 <= cx < w and mask[cy, cx]):
                continue
            y1 = max(0, cy - half)
            y2 = min(h, cy + half)
            x1 = max(0, cx - half)
            x2 = min(w, cx + half)
            sub_mask = mask[y1:y2, x1:x2]
            if sub_mask.size == 0 or float(np.mean(sub_mask)) < 0.75:
                continue
            patches.append(bg_bgr[y1:y2, x1:x2].copy())
            if len(patches) >= max_patches:
                return patches
    return patches


def classify_l1_scores(
    delta_s_txt: float,
    s_neg: float,
    cfg: L1FilterConfig,
) -> L1Decision:
    """Apply dual-threshold L1 decision rule from Research Content 1."""
    if delta_s_txt <= cfg.tau_low or s_neg >= cfg.s_neg_reject:
        return "REJECTED_BG"
    if delta_s_txt >= cfg.tau_high and s_neg < cfg.s_neg_pos_max:
        return "POSITIVE"
    return "GRAY_ZONE"


class L1SemanticPrototypeFilter:
    """GPU-lightweight SigLIP + DINOv2 L1 semantic filter with negative prototypes."""

    def __init__(
        self,
        config: L1FilterConfig | None = None,
        positive_prompts: Sequence[str] = DEFAULT_POSITIVE_PROMPTS,
        negative_prompts: Sequence[str] = DEFAULT_NEGATIVE_PROMPTS,
        device: str = "auto",
    ) -> None:
        self.config = config or L1FilterConfig()
        self.positive_prompts = list(positive_prompts)
        self.negative_prompts = list(negative_prompts)

        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        self._torch = torch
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
        self._dtype = (
            torch.float16 if (self._is_cuda and self.config.use_fp16) else torch.float32
        )

        # 1. Load SigLIP and pre-encode all text prompts once
        self._siglip_processor = AutoProcessor.from_pretrained(
            self.config.siglip_model_id
        )
        self._siglip_model = AutoModel.from_pretrained(self.config.siglip_model_id)
        self._siglip_model.eval()
        self._siglip_model.to(device=self._device, dtype=self._dtype)

        all_prompts = self.positive_prompts + self.negative_prompts
        self._n_pos = len(self.positive_prompts)
        text_inputs = self._siglip_processor(
            text=all_prompts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = {k: v.to(self._device) for k, v in text_inputs.items()}
        with torch.inference_mode():
            text_out = self._siglip_model.get_text_features(**text_inputs)
            if not isinstance(text_out, torch.Tensor):
                text_out = (
                    text_out.pooler_output
                    if hasattr(text_out, "pooler_output")
                    else text_out[0]
                )
            text_embeds = text_out.float()
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True).clamp(
                min=1e-6
            )
        self._text_embeds = text_embeds.to(device=self._device, dtype=torch.float32)
        self._logit_scale = float(self._siglip_model.logit_scale.detach().exp().item())
        self._logit_bias = (
            float(self._siglip_model.logit_bias.detach().item())
            if getattr(self._siglip_model, "logit_bias", None) is not None
            else 0.0
        )

        # 2. Load DINOv2-small for negative visual prototype matching
        self._dino_processor = AutoImageProcessor.from_pretrained(
            self.config.dinov2_model_id
        )
        self._dino_model = AutoModel.from_pretrained(self.config.dinov2_model_id)
        self._dino_model.eval()
        self._dino_model.to(device=self._device, dtype=self._dtype)

        self._neg_prototypes: torch.Tensor | None = None

    @property
    def num_negative_prototypes(self) -> int:
        """Number of visual prototypes currently loaded in E_neg."""
        if self._neg_prototypes is None:
            return 0
        return int(self._neg_prototypes.shape[0])

    def __enter__(self) -> L1SemanticPrototypeFilter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _encode_dinov2_bgr(self, patches_bgr: Sequence[np.ndarray]):
        torch = self._torch
        rgb_list = [cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in patches_bgr]
        inputs = self._dino_processor(images=rgb_list, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            device=self._device, dtype=self._dtype, non_blocking=self._is_cuda
        )
        with torch.inference_mode():
            if self._is_cuda and self._dtype == torch.float16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self._dino_model(pixel_values=pixel_values)
            else:
                out = self._dino_model(pixel_values=pixel_values)
            cls_emb = out.last_hidden_state[:, 0, :].float()
            cls_emb = cls_emb / cls_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return cls_emb

    def seed_road_prototypes_from_background(
        self,
        bg_bgr: np.ndarray,
        roi_mask: np.ndarray | None,
    ) -> int:
        """Auto-build zero-annotation negative prototype bank E_neg from Road ROI."""
        patches = sample_road_background_patches(
            bg_bgr,
            roi_mask=roi_mask,
            max_patches=self.config.road_prototype_samples,
        )
        if not patches:
            return 0
        self._neg_prototypes = self._encode_dinov2_bgr(patches)
        if self._is_cuda:
            self._torch.cuda.synchronize(self._device)
        return self.num_negative_prototypes

    def screen_candidates(
        self,
        frame_bgr: np.ndarray,
        candidates: Sequence[StaticCandidate],
    ) -> tuple[list[L1CandidateResult], float]:
        """Screen static candidates with SigLIP + DINOv2 negative prototypes."""
        if not candidates:
            return [], 0.0

        torch = self._torch
        t0 = time.perf_counter()

        crops_bgr = [
            crop_expanded_roi(
                frame_bgr,
                c.bbox_xyxy,
                expand_scale=self.config.expand_scale,
                min_crop_size=self.config.min_crop_size,
            )
            for c in candidates
        ]
        crops_rgb = [cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in crops_bgr]

        # SigLIP image embedding & calibrated sigmoid probabilities
        sig_inputs = self._siglip_processor(images=crops_rgb, return_tensors="pt")
        sig_pv = sig_inputs["pixel_values"].to(
            device=self._device, dtype=self._dtype, non_blocking=self._is_cuda
        )
        with torch.inference_mode():
            if self._is_cuda and self._dtype == torch.float16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    img_out = self._siglip_model.get_image_features(pixel_values=sig_pv)
            else:
                img_out = self._siglip_model.get_image_features(pixel_values=sig_pv)
            if not isinstance(img_out, torch.Tensor):
                img_out = (
                    img_out.pooler_output
                    if hasattr(img_out, "pooler_output")
                    else img_out[0]
                )
            img_embeds = img_out.float()
            img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True).clamp(
                min=1e-6
            )
            logits = (
                img_embeds @ self._text_embeds.T
            ) * self._logit_scale + self._logit_bias
            probs = torch.sigmoid(logits).cpu().numpy()

        # DINOv2 negative prototype similarity
        if self._neg_prototypes is not None and self.num_negative_prototypes > 0:
            dino_embeds = self._encode_dinov2_bgr(crops_bgr)
            with torch.inference_mode():
                sims = (dino_embeds @ self._neg_prototypes.T).max(dim=-1).values
                s_neg_list = sims.cpu().tolist()
        else:
            s_neg_list = [0.0] * len(candidates)

        all_prompts = self.positive_prompts + self.negative_prompts
        results: list[L1CandidateResult] = []
        for idx, cand in enumerate(candidates):
            row = probs[idx]
            pos_score = float(np.max(row[: self._n_pos]))
            neg_score = float(np.max(row[self._n_pos :]))
            delta_s = pos_score - neg_score
            s_neg = float(s_neg_list[idx])
            top_prompt = all_prompts[int(np.argmax(row))]
            decision = classify_l1_scores(delta_s, s_neg, self.config)
            results.append(
                L1CandidateResult(
                    candidate=cand,
                    decision=decision,
                    pos_score=round(pos_score, 4),
                    neg_score=round(neg_score, 4),
                    delta_s_txt=round(delta_s, 4),
                    s_neg=round(s_neg, 4),
                    top_prompt=top_prompt,
                )
            )

        if self._is_cuda:
            torch.cuda.synchronize(self._device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, elapsed_ms

    def close(self) -> None:
        """Release SigLIP, DINOv2 weights and prototype tensors cleanly."""
        torch = self._torch
        for attr in (
            "_siglip_model",
            "_siglip_processor",
            "_dino_model",
            "_dino_processor",
            "_text_embeds",
            "_neg_prototypes",
        ):
            if hasattr(self, attr) and getattr(self, attr) is not None:
                setattr(self, attr, None)
        gc.collect()
        if self._is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
