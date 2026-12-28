"""Perception module for open-set traffic anomaly understanding."""

from .dfine_detector import ClosedSetDetection, DFineClosedSetDetector
from .dual_rate_bg import (
    DualRateBackgroundSubtractor,
    DualRateConfig,
    FrameResult,
    StaticCandidate,
)
from .l1_semantic_filter import (
    L1CandidateResult,
    L1FilterConfig,
    L1SemanticPrototypeFilter,
)
from .l2_vlm_arbiter import (
    L2ArbiterConfig,
    L2Verdict,
    L2VLMArbiter,
    SpatialArbiterCache,
)

__all__ = [
    "ClosedSetDetection",
    "DFineClosedSetDetector",
    "DualRateBackgroundSubtractor",
    "DualRateConfig",
    "FrameResult",
    "L1CandidateResult",
    "L1FilterConfig",
    "L1SemanticPrototypeFilter",
    "L2ArbiterConfig",
    "L2Verdict",
    "L2VLMArbiter",
    "SpatialArbiterCache",
    "StaticCandidate",
]
