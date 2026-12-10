"""Data contracts for vacuum electron-beam seam pulse ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CHANNEL_NAMES: tuple[str, ...] = (
    "beam_current_ma",
    "accel_voltage_kv",
    "focus_coil_ma",
    "travel_speed_mms",
    "measured_depth_mm",
)


@dataclass(frozen=True)
class SeamPulseFrame:
    """Single pulsed electron-beam weld telemetry record along a titanium seam."""

    frame_id: str
    chamber_id: str
    pass_no: int
    station_mm: float
    pulse_ts_ms: int
    beam_current_ma: float
    accel_voltage_kv: float
    focus_coil_ma: float
    travel_speed_mms: float
    measured_depth_mm: float
    target_depth_mm: float
    spec_version: int = 1
    is_tack_weld: bool = False
    is_valid_arc: bool = True
    vapor_plume_index: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SeamPulseFrame":
        return cls(
            str(payload["frame_id"]), str(payload["chamber_id"]), int(payload["pass_no"]),
            float(payload["station_mm"]), int(payload["pulse_ts_ms"]),
            float(payload["beam_current_ma"]), float(payload["accel_voltage_kv"]),
            float(payload["focus_coil_ma"]), float(payload["travel_speed_mms"]),
            float(payload["measured_depth_mm"]), float(payload["target_depth_mm"]),
            int(payload.get("spec_version", 1)), bool(payload.get("is_tack_weld", False)),
            bool(payload.get("is_valid_arc", True)), float(payload.get("vapor_plume_index", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def feature_vector(self) -> tuple[float, float, float, float]:
        return (self.beam_current_ma, self.accel_voltage_kv, self.focus_coil_ma, self.travel_speed_mms)

    def is_active_seam(self) -> bool:
        return (not self.is_tack_weld) and self.is_valid_arc


@dataclass(frozen=True)
class IntakePolicy:
    """Validation and causal window parameters for seam pulse ingestion."""

    cutoff_ts_ms: int | None = None
    min_ts_ms: int = 0
    min_travel_speed_mms: float = 0.01
    max_beam_current_ma: float = 500.0
    max_accel_voltage_kv: float = 1.0e9
    allow_negative_station: bool = False


@dataclass(frozen=True)
class RejectedPulse:
    """Audit entry describing why a telemetry frame was rejected at intake."""

    frame_id: str
    chamber_id: str
    pulse_ts_ms: int
    reason: str
    detail: str


@dataclass(frozen=True)
class IntakeResult:
    """Canonicalized output of seam pulse ingestion."""

    active_frames: tuple[SeamPulseFrame, ...]
    masked_frames: tuple[SeamPulseFrame, ...]
    rejected: tuple[RejectedPulse, ...]
    duplicate_count: int
    active_digest: str
    chambers_seen: tuple[str, ...] = field(default_factory=tuple)

    @property
    def active_count(self) -> int:
        return len(self.active_frames)

    @property
    def masked_count(self) -> int:
        return len(self.masked_frames)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)
