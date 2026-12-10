"""Micro-batch weld-penetration gradient accumulation, clipping, decay, and fencing."""

from .contracts import (
    DEFAULT_PARAM_DIM,
    BeamOptimizerConfig,
    BeamParamState,
    BeamStepResult,
    GradientFenceError,
)
from .service import (
    BeamParamStepService,
    clip_gradient_l2,
    compute_pass_decay_lr,
)

__all__ = [
    "DEFAULT_PARAM_DIM",
    "BeamOptimizerConfig",
    "BeamParamState",
    "BeamParamStepService",
    "BeamStepResult",
    "GradientFenceError",
    "clip_gradient_l2",
    "compute_pass_decay_lr",
]
