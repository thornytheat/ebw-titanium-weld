"""Offset-shifted penetration feature normalization and arc confidence weighting."""

from .contracts import (
    ChamberCalibration,
    ChamberChannelCalibration,
    ChannelMoment,
    NormalizedPulse,
    PenetrationNormConfig,
    PenetrationStats,
)
from .service import (
    ChamberCalibrationService,
    PenetrationNormService,
    build_chamber_calibrations,
    compute_channel_moment,
    merge_channel_moments,
    stable_arc_weights,
)

__all__ = [
    "ChamberCalibration",
    "ChamberChannelCalibration",
    "ChamberCalibrationService",
    "ChannelMoment",
    "NormalizedPulse",
    "PenetrationNormConfig",
    "PenetrationStats",
    "PenetrationNormService",
    "build_chamber_calibrations",
    "compute_channel_moment",
    "merge_channel_moments",
    "stable_arc_weights",
]
