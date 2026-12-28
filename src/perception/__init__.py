"""Perception module for open-set traffic anomaly understanding."""

from .dfine_detector import ClosedSetDetection, DFineClosedSetDetector
from .dual_rate_bg import (
    DualRateBackgroundSubtractor,
    DualRateConfig,
    FrameResult,
    StaticCandidate,
)

__all__ = [
    "ClosedSetDetection",
    "DFineClosedSetDetector",
    "DualRateBackgroundSubtractor",
    "DualRateConfig",
    "FrameResult",
    "StaticCandidate",
]
