"""Vapor-plume spatter anomaly attenuation, quarantine gate, and spec-version fencing."""

from .contracts import (
    QuarantineRecord,
    SpatterGateConfig,
    SpatterGateDecision,
    StaleSpecVersionError,
)
from .service import (
    SpatterDriftGateService,
    attenuate_plume_weight,
    normalize_thermal_spike_weights,
)

__all__ = [
    "QuarantineRecord",
    "SpatterDriftGateService",
    "SpatterGateConfig",
    "SpatterGateDecision",
    "StaleSpecVersionError",
    "attenuate_plume_weight",
    "normalize_thermal_spike_weights",
]
