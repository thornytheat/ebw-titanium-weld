"""Data contracts for vapor-plume spatter gating and stale spec rejection."""

from __future__ import annotations

from dataclasses import dataclass


class StaleSpecVersionError(ValueError):
    """Raised when incoming weld frames carry a stale or mismatched spec version."""


@dataclass(frozen=True)
class SpatterGateConfig:
    """Thresholds for vapor-plume attenuation, quarantine, and thermal scaling."""

    attenuation_plume_start: float = 0.8
    quarantine_plume_threshold: float = 3.5
    quarantine_depth_delta_mm: float = 3.0
    attenuation_beta: float = 1.25
    thermal_scale: float = 1.0
    strict_spec_fence: bool = True


@dataclass(frozen=True)
class QuarantineRecord:
    """Audit record for a pulse frame quarantined due to spatter or drift."""

    frame_id: str
    chamber_id: str
    spec_version: int
    vapor_plume_index: float
    depth_delta_mm: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "chamber_id": self.chamber_id,
            "spec_version": self.spec_version,
            "vapor_plume_index": self.vapor_plume_index,
            "depth_delta_mm": self.depth_delta_mm,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpatterGateDecision:
    """Evaluation outcome of the spatter drift gate for a batch of seam pulses."""

    active_spec_version: int
    frame_weights: dict[str, float]
    normalized_thermal_weights: dict[str, float]
    attenuated_frame_ids: tuple[str, ...]
    quarantined: tuple[QuarantineRecord, ...]
    stale_rejected_ids: tuple[str, ...]

    @property
    def quarantined_count(self) -> int:
        return len(self.quarantined)

    @property
    def attenuated_count(self) -> int:
        return len(self.attenuated_frame_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "active_spec_version": self.active_spec_version,
            "accepted_count": sum(1 for w in self.frame_weights.values() if w > 0.0),
            "attenuated_count": self.attenuated_count,
            "quarantined_count": self.quarantined_count,
            "stale_rejected_count": len(self.stale_rejected_ids),
            "quarantined": [q.to_dict() for q in self.quarantined],
        }
