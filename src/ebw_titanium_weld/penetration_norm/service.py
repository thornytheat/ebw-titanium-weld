"""Offset-shifted moment aggregation, zero-variance guard, and log-domain weighting."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Mapping, Sequence

from ebw_titanium_weld.seam_pulse_intake.contracts import SeamPulseFrame

from .contracts import (
    ALL_STAT_CHANNELS,
    NORM_FEATURE_CHANNELS,
    ChamberCalibration,
    ChamberChannelCalibration,
    ChannelMoment,
    NormalizedPulse,
    PenetrationNormConfig,
    PenetrationStats,
)


def _to_dec(value: float) -> Decimal:
    return Decimal(str(value))


def compute_channel_moment(
    channel: str,
    values: Sequence[float],
    variance_eps: float = 1e-18,
) -> ChannelMoment:
    """Compute shift-anchored mean and centered second moment without cancellation."""
    n = len(values)
    if n == 0:
        return ChannelMoment(channel, 0, 0.0, 0.0, 0.0, True)

    anchor_f = min(values)
    anchor_d = _to_dec(anchor_f)
    shifted = [_to_dec(v) - anchor_d for v in values]
    n_dec = Decimal(n)
    mean_off_d = sum(shifted, Decimal(0)) / n_dec
    sum_sq_d = sum(((delta - mean_off_d) ** 2 for delta in shifted), Decimal(0))
    var_f = float(sum_sq_d / n_dec)
    is_zero = (n <= 1) or (var_f <= variance_eps)
    return ChannelMoment(channel, n, anchor_f, float(mean_off_d), 0.0 if is_zero else float(sum_sq_d), is_zero)


def merge_channel_moments(
    left: ChannelMoment,
    right: ChannelMoment,
    variance_eps: float = 1e-18,
) -> ChannelMoment:
    """Combine two shard moments with exact shift alignment and order symmetry."""
    if left.channel != right.channel:
        raise ValueError(f"channel mismatch: {left.channel} != {right.channel}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    n_a, n_b = Decimal(left.count), Decimal(right.count)
    n_total = n_a + n_b
    anchor_d = _to_dec(min(left.anchor, right.anchor))
    mean_a = (_to_dec(left.anchor) - anchor_d) + _to_dec(left.mean_offset)
    mean_b = (_to_dec(right.anchor) - anchor_d) + _to_dec(right.mean_offset)
    delta_ab = mean_b - mean_a
    merged_mean = (n_a * mean_a + n_b * mean_b) / n_total
    merged_sq = _to_dec(left.sum_sq_dev) + _to_dec(right.sum_sq_dev) + (delta_ab * delta_ab) * (n_a * n_b) / n_total
    is_zero = float(merged_sq / n_total) <= variance_eps
    return ChannelMoment(
        left.channel, left.count + right.count, float(anchor_d), float(merged_mean),
        0.0 if is_zero else float(merged_sq), is_zero,
    )


def stable_arc_weights(raw_scores: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Normalize extreme arc-stability scores via max-shifted exponential scaling."""
    if not raw_scores:
        return ()
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and > 0")
    scaled = [float(s) / temperature for s in raw_scores]
    peak = max(scaled)
    if not math.isfinite(peak):
        raise ValueError("raw_scores must contain only finite values")
    exps = [0.0 if (v - peak) < -700.0 else math.exp(v - peak) for v in scaled]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return tuple(1.0 / len(raw_scores) for _ in raw_scores)
    return tuple(v / denom for v in exps)


def _finite_positive(value: float, eps: float) -> bool:
    return math.isfinite(value) and value > eps


def build_chamber_calibrations(
    frames: Sequence[SeamPulseFrame],
    config: PenetrationNormConfig | None = None,
    gate_weights: Mapping[str, float] | None = None,
) -> dict[str, ChamberCalibration]:
    """Build prompt per-chamber calibrations with shared-baseline shrinkage.

    Every chamber that contributes at least one gate-accepted active frame gets a
    calibration result immediately.  Small chambers are shrunk toward the pooled
    cross-chamber baseline, while the raw chamber-vs-shared shift and a
    standardized divergence flag are retained so a shared baseline cannot silently
    mask a real chamber difference.
    """
    cfg = config or PenetrationNormConfig()
    if cfg.chamber_prior_strength <= 0.0 or not math.isfinite(cfg.chamber_prior_strength):
        raise ValueError("chamber_prior_strength must be finite and > 0")

    accepted: list[SeamPulseFrame] = []
    for frame in frames:
        if not frame.is_active_seam():
            continue
        if gate_weights is not None and gate_weights.get(frame.frame_id, 0.0) <= 0.0:
            continue
        accepted.append(frame)

    if not accepted:
        return {}

    shared_moments: dict[str, ChannelMoment] = {
        channel: compute_channel_moment(channel, [float(getattr(f, channel)) for f in accepted], cfg.variance_eps)
        for channel in ALL_STAT_CHANNELS
    }
    shared_count = len(accepted)

    grouped: dict[str, list[SeamPulseFrame]] = {}
    for frame in accepted:
        grouped.setdefault(frame.chamber_id, []).append(frame)

    calibrations: dict[str, ChamberCalibration] = {}
    prior = float(cfg.chamber_prior_strength)
    for chamber_id in sorted(grouped):
        chamber_frames = grouped[chamber_id]
        n = len(chamber_frames)
        channel_items: list[ChamberChannelCalibration] = []
        for channel in NORM_FEATURE_CHANNELS:
            local = compute_channel_moment(
                channel, [float(getattr(f, channel)) for f in chamber_frames], cfg.variance_eps
            )
            shared = shared_moments[channel]
            mu_c, std_c = local.mean, local.std
            mu_s, std_s = shared.mean, shared.std

            w_c = n / (n + prior)
            w_s = prior / (n + prior)
            mu_eff = w_c * mu_c + w_s * mu_s
            var_mix = (
                w_c * std_c * std_c
                + w_s * std_s * std_s
                + w_c * w_s * (mu_c - mu_s) * (mu_c - mu_s)
            )
            std_eff = math.sqrt(max(0.0, var_mix))

            se_diff = math.sqrt(
                (std_c * std_c / n if n > 0 else 0.0)
                + (std_s * std_s / shared_count if shared_count > 0 else 0.0)
            )
            delta = mu_c - mu_s
            if se_diff > cfg.variance_eps:
                divergence_z = delta / se_diff
            elif std_s > cfg.variance_eps:
                divergence_z = delta / std_s
            else:
                divergence_z = 0.0 if abs(delta) <= cfg.variance_eps else math.copysign(float("inf"), delta)
            shift_sigma = delta / std_s if std_s > cfg.variance_eps else (
                0.0 if abs(delta) <= cfg.variance_eps else math.copysign(float("inf"), delta)
            )
            detected = (
                abs(divergence_z) >= cfg.chamber_divergence_z_threshold
                or abs(shift_sigma) >= cfg.chamber_divergence_z_threshold
            )

            if n <= 0:
                source = "shared_baseline"
            elif n >= cfg.chamber_local_min_samples and not local.is_zero_variance and w_c >= 0.5:
                source = "chamber_local"
            else:
                source = "shrunk_shared_baseline"

            channel_items.append(
                ChamberChannelCalibration(
                    channel=channel,
                    chamber_id=chamber_id,
                    sample_count=n,
                    local_mean=mu_c,
                    local_std=std_c,
                    shared_mean=mu_s,
                    shared_std=std_s,
                    effective_mean=mu_eff,
                    effective_std=std_eff,
                    chamber_weight=w_c,
                    shared_weight=w_s,
                    divergence_z=divergence_z if math.isfinite(divergence_z) else math.copysign(1e9, divergence_z),
                    shift_in_shared_sigma=shift_sigma if math.isfinite(shift_sigma) else math.copysign(1e9, shift_sigma),
                    difference_detected=detected,
                    baseline_source=source,
                )
            )
        calibrations[chamber_id] = ChamberCalibration(
            chamber_id=chamber_id,
            sample_count=n,
            shared_sample_count=shared_count,
            channels=tuple(channel_items),
        )
    return calibrations


class PenetrationNormService:
    """Computes shift-invariant pass statistics and normalizes active seam frames."""

    def __init__(self, config: PenetrationNormConfig | None = None) -> None:
        self._config = config or PenetrationNormConfig()

    def fit_stats(self, frames: Sequence[SeamPulseFrame]) -> PenetrationStats:
        """Estimate channel statistics exclusively from active non-masked frames."""
        active = [f for f in frames if f.is_active_seam()]
        moments: dict[str, ChannelMoment] = {}
        zero_var: list[str] = []
        for channel in ALL_STAT_CHANNELS:
            m = compute_channel_moment(channel, [float(getattr(f, channel)) for f in active], self._config.variance_eps)
            moments[channel] = m
            if m.is_zero_variance:
                zero_var.append(channel)
        return PenetrationStats(len(active), len(frames) - len(active), len(active) == 0, moments, tuple(zero_var))

    def merge_stats(self, shards: Sequence[PenetrationStats]) -> PenetrationStats:
        """Merge shard-level PenetrationStats cleanly without order bias."""
        non_empty = [s for s in shards if not s.is_empty]
        total_masked = sum(s.masked_skipped for s in shards)
        if not non_empty:
            return self.fit_stats(())
        merged: dict[str, ChannelMoment] = {}
        zero_var: list[str] = []
        for channel in ALL_STAT_CHANNELS:
            acc = non_empty[0].moments[channel]
            for shard in non_empty[1:]:
                acc = merge_channel_moments(acc, shard.moments[channel], self._config.variance_eps)
            merged[channel] = acc
            if acc.is_zero_variance:
                zero_var.append(channel)
        return PenetrationStats(sum(s.active_count for s in non_empty), total_masked, False, merged, tuple(zero_var))

    def transform_frames(
        self,
        frames: Sequence[SeamPulseFrame],
        stats: PenetrationStats,
    ) -> tuple[NormalizedPulse, ...]:
        """Standardize active frames with zero-variance protection and arc weights."""
        if not frames:
            return ()
        active_idx = [i for i, f in enumerate(frames) if f.is_active_seam()]
        if not active_idx or stats.is_empty:
            return tuple(
                NormalizedPulse(f.frame_id, f.chamber_id, f.spec_version, (0.0, 0.0, 0.0, 0.0, 0.0),
                                f.measured_depth_mm, f.target_depth_mm, 0.0, False)
                for f in frames
            )

        weights = stable_arc_weights([-frames[i].vapor_plume_index for i in active_idx], self._config.arc_temperature)
        weight_map = dict(zip(active_idx, weights))
        clip_lim = self._config.max_zscore_clip
        result: list[NormalizedPulse] = []
        for idx, f in enumerate(frames):
            if idx not in weight_map:
                result.append(NormalizedPulse(
                    f.frame_id, f.chamber_id, f.spec_version, (0.0, 0.0, 0.0, 0.0, 0.0),
                    f.measured_depth_mm, f.target_depth_mm, 0.0, False,
                ))
                continue
            z_vals: list[float] = [1.0]
            for ch in NORM_FEATURE_CHANNELS:
                m = stats.moments[ch]
                if m.is_zero_variance or m.std <= 0.0:
                    z_vals.append(0.0)
                else:
                    z = ((float(getattr(f, ch)) - m.anchor) - m.mean_offset) / m.std
                    z_vals.append(max(-clip_lim, min(clip_lim, z)))
            result.append(NormalizedPulse(
                f.frame_id, f.chamber_id, f.spec_version,
                (z_vals[0], z_vals[1], z_vals[2], z_vals[3], z_vals[4]),
                f.measured_depth_mm, f.target_depth_mm, weight_map[idx], True,
            ))
        return tuple(result)

    def build_chamber_calibrations(
        self,
        frames: Sequence[SeamPulseFrame],
        gate_weights: Mapping[str, float] | None = None,
    ) -> dict[str, ChamberCalibration]:
        """Build chamber-specific shrinkage calibrations from gate-accepted frames."""
        return build_chamber_calibrations(frames, self._config, gate_weights)

    def transform_frames_chamber(
        self,
        frames: Sequence[SeamPulseFrame],
        calibrations: Mapping[str, ChamberCalibration],
    ) -> tuple[NormalizedPulse, ...]:
        """Standardize frames with per-chamber effective calibration moments."""
        if not frames:
            return ()
        active_idx = [i for i, f in enumerate(frames) if f.is_active_seam()]
        if not active_idx or not calibrations:
            return tuple(
                NormalizedPulse(f.frame_id, f.chamber_id, f.spec_version, (0.0, 0.0, 0.0, 0.0, 0.0),
                                f.measured_depth_mm, f.target_depth_mm, 0.0, False)
                for f in frames
            )

        weights = stable_arc_weights(
            [-frames[i].vapor_plume_index for i in active_idx], self._config.arc_temperature
        )
        weight_map = dict(zip(active_idx, weights))
        clip_lim = self._config.max_zscore_clip
        eps = self._config.variance_eps
        result: list[NormalizedPulse] = []
        for idx, f in enumerate(frames):
            cal = calibrations.get(f.chamber_id)
            if idx not in weight_map or cal is None:
                result.append(NormalizedPulse(
                    f.frame_id, f.chamber_id, f.spec_version, (0.0, 0.0, 0.0, 0.0, 0.0),
                    f.measured_depth_mm, f.target_depth_mm, 0.0, False,
                ))
                continue
            channel_cal = cal.channel_map
            z_vals: list[float] = [1.0]
            for ch in NORM_FEATURE_CHANNELS:
                cc = channel_cal.get(ch)
                value = float(getattr(f, ch))
                if cc is None or cc.effective_std <= eps or not math.isfinite(cc.effective_std):
                    z = 0.0
                else:
                    z = (value - cc.effective_mean) / cc.effective_std
                z_vals.append(max(-clip_lim, min(clip_lim, z)))
            result.append(NormalizedPulse(
                f.frame_id, f.chamber_id, f.spec_version,
                (z_vals[0], z_vals[1], z_vals[2], z_vals[3], z_vals[4]),
                f.measured_depth_mm, f.target_depth_mm, weight_map[idx], True,
            ))
        return tuple(result)


class ChamberCalibrationService:
    """Prompt per-chamber calibration with shared-baseline shrinkage and drift flags.

    Small-sample chambers receive an immediately usable blended calibration instead of
    being dropped, while the raw chamber-vs-shared divergence is retained and flagged so
    the shared baseline cannot silently mask genuine chamber differences.
    """

    def __init__(self, config: PenetrationNormConfig | None = None) -> None:
        self._config = config or PenetrationNormConfig()
        self._norm = PenetrationNormService(self._config)

    @property
    def config(self) -> PenetrationNormConfig:
        return self._config

    def calibrate(
        self,
        frames: Sequence[SeamPulseFrame],
        gate_weights: Mapping[str, float] | None = None,
    ) -> dict[str, ChamberCalibration]:
        """Return one :class:`ChamberCalibration` per gate-accepted chamber."""
        return build_chamber_calibrations(frames, self._config, gate_weights)

    def calibrate_to_dicts(
        self,
        frames: Sequence[SeamPulseFrame],
        gate_weights: Mapping[str, float] | None = None,
    ) -> dict[str, dict[str, object]]:
        """JSON-friendly calibration mapping for APIs and ledgers."""
        return {cid: cal.to_dict() for cid, cal in self.calibrate(frames, gate_weights).items()}

    def detect_chamber_differences(
        self,
        frames: Sequence[SeamPulseFrame],
        gate_weights: Mapping[str, float] | None = None,
    ) -> dict[str, dict[str, object]]:
        """Return only chambers whose standardized shift crosses the divergence threshold."""
        return {
            cid: cal.to_dict()
            for cid, cal in self.calibrate(frames, gate_weights).items()
            if cal.difference_detected
        }

    def transform(
        self,
        frames: Sequence[SeamPulseFrame],
        calibrations: Mapping[str, ChamberCalibration] | None = None,
    ) -> tuple[NormalizedPulse, ...]:
        """Apply chamber-specific calibration transforms (building stats when omitted)."""
        if calibrations is None:
            calibrations = self.calibrate(frames)
        return self._norm.transform_frames_chamber(frames, calibrations)
