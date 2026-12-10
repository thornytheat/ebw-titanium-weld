"""Data contracts for shifted-moment telemetry normalization."""

from __future__ import annotations

from dataclasses import dataclass, field


NORM_FEATURE_CHANNELS: tuple[str, ...] = (
    "beam_current_ma",
    "accel_voltage_kv",
    "focus_coil_ma",
    "travel_speed_mms",
)

ALL_STAT_CHANNELS: tuple[str, ...] = NORM_FEATURE_CHANNELS + ("measured_depth_mm",)


@dataclass(frozen=True)
class PenetrationNormConfig:
    """Numerical guards for centered moment estimation and confidence weighting."""

    variance_eps: float = 1e-18
    arc_temperature: float = 1.0
    max_zscore_clip: float = 12.0


@dataclass(frozen=True)
class ChannelMoment:
    """Shift-anchored sufficient statistics for one telemetry channel."""

    channel: str
    count: int
    anchor: float
    mean_offset: float
    sum_sq_dev: float
    is_zero_variance: bool

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor + self.mean_offset

    @property
    def variance(self) -> float:
        if self.count <= 1 or self.is_zero_variance:
            return 0.0
        return max(0.0, self.sum_sq_dev / self.count)

    @property
    def std(self) -> float:
        if self.is_zero_variance or self.count <= 1:
            return 0.0
        return self.variance ** 0.5

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class PenetrationStats:
    """Aggregated channel moments across an active titanium weld pass."""

    active_count: int
    masked_skipped: int
    is_empty: bool
    moments: dict[str, ChannelMoment]
    zero_variance_channels: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "active_count": self.active_count,
            "masked_skipped": self.masked_skipped,
            "is_empty": self.is_empty,
            "zero_variance_channels": list(self.zero_variance_channels),
            "moments": {k: v.to_dict() for k, v in self.moments.items()},
        }


@dataclass(frozen=True)
class NormalizedPulse:
    """Standardized pulse features with bias term and arc confidence weight."""

    frame_id: str
    chamber_id: str
    spec_version: int
    features: tuple[float, float, float, float, float]
    measured_depth_mm: float
    target_depth_mm: float
    arc_confidence_weight: float
    is_active: bool
