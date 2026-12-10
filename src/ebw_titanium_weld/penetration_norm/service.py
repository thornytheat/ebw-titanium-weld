"""Offset-shifted moment aggregation, zero-variance guard, and log-domain weighting."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Sequence

from ebw_titanium_weld.seam_pulse_intake.contracts import SeamPulseFrame

from .contracts import (
    ALL_STAT_CHANNELS,
    NORM_FEATURE_CHANNELS,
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
