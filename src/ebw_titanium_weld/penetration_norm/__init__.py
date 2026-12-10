"""Offset-shifted penetration feature normalization and arc confidence weighting."""

from .contracts import (
    ChannelMoment,
    NormalizedPulse,
    PenetrationNormConfig,
    PenetrationStats,
)
from .service import (
    PenetrationNormService,
    compute_channel_moment,
    merge_channel_moments,
    stable_arc_weights,
)

__all__ = [
    "ChannelMoment",
    "NormalizedPulse",
    "PenetrationNormConfig",
    "PenetrationNormService",
    "PenetrationStats",
    "compute_channel_moment",
    "merge_channel_moments",
    "stable_arc_weights",
]
