"""Spatter outlier attenuation, quarantine gate, and overflow-safe thermal weights."""

from __future__ import annotations

import math
from typing import Sequence

from ebw_titanium_weld.seam_pulse_intake.contracts import SeamPulseFrame

from .contracts import (
    QuarantineRecord,
    SpatterGateConfig,
    SpatterGateDecision,
    StaleSpecVersionError,
)


def normalize_thermal_spike_weights(
    thermal_logits: Sequence[float],
    scale: float = 1.0,
) -> tuple[float, ...]:
    """Normalize extreme thermal-spike logits safely in shifted exponential domain."""
    if not thermal_logits:
        return ()
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError("scale must be finite and > 0")

    scaled: list[float] = []
    for raw in thermal_logits:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("thermal_logits must contain only finite numbers")
        scaled.append(val * scale)

    peak = max(scaled)
    exps: list[float] = []
    for val in scaled:
        delta = val - peak
        if delta < -700.0:
            exps.append(0.0)
        else:
            exps.append(math.exp(delta))

    total = math.fsum(exps)
    if total <= 0.0 or not math.isfinite(total):
        even = 1.0 / len(thermal_logits)
        return tuple(even for _ in thermal_logits)
    return tuple(v / total for v in exps)


def attenuate_plume_weight(
    vapor_plume_index: float,
    config: SpatterGateConfig,
) -> float:
    """Compute partition-invariant per-frame weight in [0.0, 1.0] from plume severity."""
    if not math.isfinite(vapor_plume_index) or vapor_plume_index < 0.0:
        return 0.0
    if vapor_plume_index >= config.quarantine_plume_threshold:
        return 0.0
    if vapor_plume_index <= config.attenuation_plume_start:
        return 1.0
    excess = vapor_plume_index - config.attenuation_plume_start
    exponent = -config.attenuation_beta * excess
    if exponent < -700.0:
        return 0.0
    return math.exp(exponent)


class SpatterDriftGateService:
    """Screens titanium weld pulses for vapor-plume spikes and stale spec versions."""

    def __init__(
        self,
        config: SpatterGateConfig | None = None,
        active_spec_version: int = 1,
    ) -> None:
        if active_spec_version < 1:
            raise ValueError("active_spec_version must be >= 1")
        self._config = config or SpatterGateConfig()
        self._active_spec_version = active_spec_version
        self._chamber_quarantine_counts: dict[str, int] = {}

    @property
    def active_spec_version(self) -> int:
        return self._active_spec_version

    @property
    def chamber_quarantine_counts(self) -> dict[str, int]:
        return dict(self._chamber_quarantine_counts)

    def sync_spec_version(self, target_spec_version: int) -> None:
        """Update active spec fence and reset chamber drift history on rollback/upgrade."""
        if target_spec_version < 1:
            raise ValueError("target_spec_version must be >= 1")
        self._active_spec_version = target_spec_version
        self._chamber_quarantine_counts.clear()

    def evaluate_frames(
        self,
        frames: Sequence[SeamPulseFrame],
        expected_spec_version: int | None = None,
    ) -> SpatterGateDecision:
        """Assign per-frame weights, quarantine spatter outliers, and reject stale specs."""
        fence_version = (
            self._active_spec_version
            if expected_spec_version is None
            else expected_spec_version
        )
        cfg = self._config

        frame_weights: dict[str, float] = {}
        attenuated_ids: list[str] = []
        quarantined: list[QuarantineRecord] = []
        stale_ids: list[str] = []
        accepted_ids: list[str] = []
        accepted_logits: list[float] = []

        for frame in frames:
            if frame.spec_version != fence_version:
                stale_ids.append(frame.frame_id)
                if cfg.strict_spec_fence:
                    raise StaleSpecVersionError(
                        f"frame {frame.frame_id} spec_version {frame.spec_version} != active v{fence_version}"
                    )
                frame_weights[frame.frame_id] = 0.0
                continue

            if not frame.is_active_seam():
                frame_weights[frame.frame_id] = 0.0
                continue

            depth_delta = abs(frame.measured_depth_mm - frame.target_depth_mm)
            quarantine_reason: str | None = None
            if frame.vapor_plume_index >= cfg.quarantine_plume_threshold:
                quarantine_reason = "severe_vapor_plume_spatter"
            elif depth_delta >= cfg.quarantine_depth_delta_mm:
                quarantine_reason = "extreme_penetration_excursion"

            if quarantine_reason is not None:
                frame_weights[frame.frame_id] = 0.0
                quarantined.append(
                    QuarantineRecord(
                        frame_id=frame.frame_id,
                        chamber_id=frame.chamber_id,
                        spec_version=frame.spec_version,
                        vapor_plume_index=frame.vapor_plume_index,
                        depth_delta_mm=depth_delta,
                        reason=quarantine_reason,
                    )
                )
                self._chamber_quarantine_counts[frame.chamber_id] = (
                    self._chamber_quarantine_counts.get(frame.chamber_id, 0) + 1
                )
                continue

            weight = attenuate_plume_weight(frame.vapor_plume_index, cfg)
            frame_weights[frame.frame_id] = weight
            if weight < 1.0:
                attenuated_ids.append(frame.frame_id)
            accepted_ids.append(frame.frame_id)
            accepted_logits.append(-(frame.vapor_plume_index + 0.5 * depth_delta))

        normalized_thermal: dict[str, float] = {}
        if accepted_ids:
            norm_vals = normalize_thermal_spike_weights(
                accepted_logits,
                scale=cfg.thermal_scale,
            )
            normalized_thermal = dict(zip(accepted_ids, norm_vals))

        return SpatterGateDecision(
            active_spec_version=fence_version,
            frame_weights=frame_weights,
            normalized_thermal_weights=normalized_thermal,
            attenuated_frame_ids=tuple(sorted(attenuated_ids)),
            quarantined=tuple(quarantined),
            stale_rejected_ids=tuple(sorted(stale_ids)),
        )

    def score_chamber_outlier_weights(
        self,
        chamber_thermal_peaks: dict[str, float],
    ) -> dict[str, float]:
        """Compute overflow-safe attenuation weights across multiple vacuum chambers."""
        if not chamber_thermal_peaks:
            return {}
        ordered_chambers = sorted(chamber_thermal_peaks.keys())
        logits = [-float(chamber_thermal_peaks[cid]) for cid in ordered_chambers]
        weights = normalize_thermal_spike_weights(logits, scale=self._config.thermal_scale)
        return dict(zip(ordered_chambers, weights))
