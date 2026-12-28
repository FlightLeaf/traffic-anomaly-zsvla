"""GPU-optimized D-FINE-M closed-set detector for traffic base classes.

Uses Hugging Face `transformers` (`ustc-community/dfine-medium-coco`, Apache-2.0)
with strict GPU memory governance aligned to Research Content 1:
- Optional per-process CUDA VRAM hard quota (`vram_fraction`, default 0.25 on 22 GB L4)
- Native FP16 autocast + `torch.inference_mode()` (zero autograd overhead)
- Dynamic micro-batch inference with pinned host memory & non-blocking H2D copy
- Explicit deterministic GPU memory release on `close()` / context manager exit
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .dual_rate_bg import BBoxXYXY

# Traffic-relevant COCO class names grouped into 3 project base categories.
TRAFFIC_CLASS_TO_GROUP: dict[str, str] = {
    "person": "person",
    "bicycle": "non_motor_vehicle",
    "motorcycle": "non_motor_vehicle",
    "car": "motor_vehicle",
    "bus": "motor_vehicle",
    "truck": "motor_vehicle",
}


@dataclass(slots=True)
class ClosedSetDetection:
    """Single closed-set traffic detection output."""

    bbox_xyxy: BBoxXYXY
    score: float
    label_name: str
    base_group: str


@dataclass(slots=True)
class DetectorStats:
    """Inference timing and GPU memory telemetry."""

    device: str
    dtype: str
    model_id: str
    vram_fraction_cap: float | None
    peak_vram_mb: float
    current_vram_mb: float


class DFineClosedSetDetector:
    """NMS-free D-FINE-M detector with bounded GPU VRAM and micro-batching."""

    def __init__(
        self,
        model_id: str = "ustc-community/dfine-medium-coco",
        conf_thresh: float = 0.30,
        device: str = "auto",
        use_fp16: bool = True,
        vram_fraction: float | None = 0.25,
    ) -> None:
        self.model_id = model_id
        self.conf_thresh = conf_thresh
        self.use_fp16 = use_fp16
        self.vram_fraction = vram_fraction

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        import torch
        from transformers import AutoImageProcessor, DFineForObjectDetection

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
            torch.float16 if (self._is_cuda and self.use_fp16) else torch.float32
        )

        if self._is_cuda:
            device_index = self._device.index if self._device.index is not None else 0
            torch.backends.cudnn.benchmark = True
            if self.vram_fraction is not None and 0.0 < self.vram_fraction <= 1.0:
                torch.cuda.set_per_process_memory_fraction(
                    self.vram_fraction, device=device_index
                )
            torch.cuda.reset_peak_memory_stats(device_index)

        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = DFineForObjectDetection.from_pretrained(self.model_id)
        self._model.eval()
        self._model.to(device=self._device, dtype=self._dtype)

        # Warmup one dummy forward pass so CUDA graphs/kernels stabilize before timing
        if self._is_cuda:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.detect_batch([dummy])
            torch.cuda.synchronize(self._device)

    def __enter__(self) -> DFineClosedSetDetector:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def detect_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
    ) -> tuple[list[list[ClosedSetDetection]], float]:
        """Run micro-batched closed-set detection on a list of BGR frames.

        Returns:
            (per_frame_detections, total_batch_elapsed_ms)
        """
        if not frames_bgr:
            return [], 0.0

        torch = self._torch
        t0 = time.perf_counter()

        rgb_list = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        target_sizes = torch.tensor(
            [[f.shape[0], f.shape[1]] for f in frames_bgr],
            dtype=torch.int64,
        )

        inputs = self._processor(images=rgb_list, return_tensors="pt")
        if self._is_cuda:
            pixel_values = (
                inputs["pixel_values"]
                .pin_memory()
                .to(
                    device=self._device,
                    dtype=self._dtype,
                    non_blocking=True,
                )
            )
            model_inputs = {"pixel_values": pixel_values}
        else:
            model_inputs = {"pixel_values": inputs["pixel_values"].to(self._device)}

        with torch.inference_mode():
            if self._is_cuda and self._dtype == torch.float16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self._model(**model_inputs)
            else:
                outputs = self._model(**model_inputs)

            # Move lightweight logits/boxes back to CPU for post-processing
            outputs.logits = outputs.logits.float().cpu()
            outputs.pred_boxes = outputs.pred_boxes.float().cpu()

        processed = self._processor.post_process_object_detection(
            outputs,
            threshold=self.conf_thresh,
            target_sizes=target_sizes,
        )

        id2label = self._model.config.id2label
        batch_results: list[list[ClosedSetDetection]] = []
        for frame_out, frame in zip(processed, frames_bgr):
            h, w = frame.shape[:2]
            dets: list[ClosedSetDetection] = []
            scores = frame_out["scores"].tolist()
            labels = frame_out["labels"].tolist()
            boxes = frame_out["boxes"].tolist()
            for score, label_id, box in zip(scores, labels, boxes):
                label_name = str(id2label.get(int(label_id), "")).lower()
                group = TRAFFIC_CLASS_TO_GROUP.get(label_name)
                if group is None:
                    continue
                x1 = max(0, min(w - 1, int(round(box[0]))))
                y1 = max(0, min(h - 1, int(round(box[1]))))
                x2 = max(x1 + 1, min(w, int(round(box[2]))))
                y2 = max(y1 + 1, min(h, int(round(box[3]))))
                dets.append(
                    ClosedSetDetection(
                        bbox_xyxy=(x1, y1, x2, y2),
                        score=float(score),
                        label_name=label_name,
                        base_group=group,
                    )
                )
            batch_results.append(dets)

        if self._is_cuda:
            torch.cuda.synchronize(self._device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return batch_results, elapsed_ms

    def get_stats(self) -> DetectorStats:
        """Return device, dtype, and CUDA VRAM usage telemetry."""
        torch = self._torch
        if self._is_cuda:
            peak_mb = torch.cuda.max_memory_allocated(self._device) / (1024**2)
            cur_mb = torch.cuda.memory_allocated(self._device) / (1024**2)
        else:
            peak_mb = 0.0
            cur_mb = 0.0
        return DetectorStats(
            device=str(self._device),
            dtype=str(self._dtype).replace("torch.", ""),
            model_id=self.model_id,
            vram_fraction_cap=self.vram_fraction if self._is_cuda else None,
            peak_vram_mb=round(peak_mb, 1),
            current_vram_mb=round(cur_mb, 1),
        )

    def close(self) -> None:
        """Explicitly release model weights and free cached CUDA memory."""
        torch = self._torch
        if hasattr(self, "_model") and self._model is not None:
            del self._model
            self._model = None
        if hasattr(self, "_processor") and self._processor is not None:
            del self._processor
            self._processor = None
        gc.collect()
        if self._is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
