"""Micro-batch penetration gradient accumulation with L2 clipping and spec fencing."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from ebw_titanium_weld.chamber_reducer.contracts import (
    ChamberContribution,
    ChamberShardTotals,
    SpecVersionFenceError,
)
from ebw_titanium_weld.chamber_reducer.service import ChamberDyadicReducer
from ebw_titanium_weld.penetration_norm.contracts import NormalizedPulse

from .contracts import (
    DEFAULT_PARAM_DIM,
    BeamOptimizerConfig,
    BeamParamState,
    BeamStepResult,
    GradientFenceError,
)


def compute_pass_decay_lr(config: BeamOptimizerConfig, step_index: int) -> float:
    """Compute monotonically decaying learning rate bounded below by min_lr."""
    if step_index < 0:
        raise ValueError("step_index must be >= 0")
    return max(config.min_lr, config.base_lr / (1.0 + config.decay_rate * step_index))


def clip_gradient_l2(
    gradient: Sequence[float],
    clip_norm: float,
) -> tuple[tuple[float, ...], float, float, bool]:
    """Apply L2 norm clipping cleanly without division-by-zero on null gradients."""
    if clip_norm <= 0.0 or not math.isfinite(clip_norm):
        raise ValueError("clip_norm must be finite and > 0")
    raw_norm = math.sqrt(math.fsum(g * g for g in gradient))
    if not math.isfinite(raw_norm):
        raise ValueError("gradient contains non-finite values")
    if raw_norm == 0.0 or raw_norm <= clip_norm:
        return tuple(float(g) for g in gradient), raw_norm, raw_norm, False
    scale = clip_norm / raw_norm
    clipped = tuple(float(g) * scale for g in gradient)
    return clipped, raw_norm, math.sqrt(math.fsum(g * g for g in clipped)), True


class BeamParamStepService:
    """Accumulates micro-batch gradients in exact 10^12 integer space before stepping."""

    def __init__(
        self,
        config: BeamOptimizerConfig | None = None,
        initial_weights: Sequence[float] | None = None,
        spec_version: int = 1,
    ) -> None:
        self._config = config or BeamOptimizerConfig()
        if initial_weights is None:
            self._weights = (self._config.initial_bias,) + (0.0,) * (DEFAULT_PARAM_DIM - 1)
        else:
            if len(initial_weights) != DEFAULT_PARAM_DIM:
                raise ValueError(f"expected {DEFAULT_PARAM_DIM} weights")
            self._weights = tuple(float(w) for w in initial_weights)
        self._spec_version = spec_version
        self._step_index = 0
        self._staged_batches = 0
        self._reducer = ChamberDyadicReducer(dim=DEFAULT_PARAM_DIM, spec_version=spec_version)

    @property
    def spec_version(self) -> int:
        return self._spec_version

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def weights(self) -> tuple[float, ...]:
        return self._weights

    def predict_depth(self, features: Sequence[float]) -> float:
        """Linear penetration depth prediction dot(weights, features)."""
        if len(features) != len(self._weights):
            raise ValueError("feature length mismatch")
        return math.fsum(w * x for w, x in zip(self._weights, features))

    def _pulse_to_contribution(self, pulse: NormalizedPulse, explicit_weight: float | None) -> ChamberContribution:
        if pulse.spec_version != self._spec_version:
            raise GradientFenceError(f"pulse {pulse.frame_id} spec v{pulse.spec_version} != active v{self._spec_version}")
        zero_vec = (0.0,) * DEFAULT_PARAM_DIM
        if not pulse.is_active:
            return ChamberContribution(pulse.frame_id, pulse.chamber_id, pulse.spec_version, zero_vec, 0.0, 0.0, False)
        weight = pulse.arc_confidence_weight if explicit_weight is None else float(explicit_weight)
        if weight <= 0.0:
            return ChamberContribution(pulse.frame_id, pulse.chamber_id, pulse.spec_version, zero_vec, 0.0, 0.0, False)

        residual = self.predict_depth(pulse.features) - pulse.measured_depth_mm
        l2 = self._config.l2_reg
        grad = tuple(
            2.0 * residual * x_j + (2.0 * l2 * w_j if idx > 0 else 0.0)
            for idx, (x_j, w_j) in enumerate(zip(pulse.features, self._weights))
        )
        return ChamberContribution(pulse.frame_id, pulse.chamber_id, pulse.spec_version, grad, weight, residual * residual, True)

    def stage_micro_batch(
        self,
        pulses: Sequence[NormalizedPulse],
        micro_batch_key: str,
        frame_weights: Mapping[str, float] | None = None,
    ) -> ChamberShardTotals:
        """Quantize and stage one micro-batch of penetration gradients under spec fencing."""
        contributions = [
            self._pulse_to_contribution(p, None if frame_weights is None else frame_weights.get(p.frame_id))
            for p in pulses
        ]
        try:
            shard = self._reducer.reduce_shard(contributions, micro_batch_key, self._spec_version)
            self._reducer.apply_shard(micro_batch_key, shard)
        except SpecVersionFenceError as exc:
            raise GradientFenceError(str(exc)) from exc
        self._staged_batches += 1
        return shard

    def commit_accumulated_step(self) -> BeamStepResult:
        """Apply L2 clipping and pass-decay step using all staged integer gradients."""
        snap = self._reducer.snapshot()
        lr = compute_pass_decay_lr(self._config, self._step_index)
        if snap.active_count == 0 or snap.scaled_weight_sum <= 0:
            z = (0.0,) * DEFAULT_PARAM_DIM
            self._reducer.reset_for_rollback(self._spec_version)
            self._staged_batches = 0
            return BeamStepResult(
                self._spec_version, self._step_index, lr, 0.0, 0.0, False, 0.0, 0, z, z,
                self._weights, snap.scaled_vector_sum, snap.scaled_weight_sum,
            )

        raw_grad = snap.mean_vector()
        clipped_grad, raw_n, clip_n, was_clipped = clip_gradient_l2(raw_grad, self._config.clip_norm)
        new_weights = tuple(w - lr * g for w, g in zip(self._weights, clipped_grad))
        self._weights = new_weights
        self._step_index += 1
        self._reducer.reset_for_rollback(self._spec_version)
        self._staged_batches = 0
        return BeamStepResult(
            self._spec_version, self._step_index, lr, raw_n, clip_n, was_clipped, snap.mean_loss(),
            snap.active_count, raw_grad, clipped_grad, new_weights, snap.scaled_vector_sum, snap.scaled_weight_sum,
        )

    def rollback_to_state(self, target_spec_version: int, weights: Sequence[float], step_index: int) -> BeamParamState:
        """Restore weights and wipe staged micro-batch buffers to isolate stale gradients."""
        if target_spec_version < 1 or step_index < 0 or len(weights) != DEFAULT_PARAM_DIM:
            raise ValueError("invalid rollback state arguments")
        self._spec_version = target_spec_version
        self._weights = tuple(float(w) for w in weights)
        self._step_index = step_index
        self._staged_batches = 0
        self._reducer.reset_for_rollback(target_spec_version)
        return self.state()

    def state(self) -> BeamParamState:
        snap = self._reducer.snapshot()
        return BeamParamState(self._spec_version, self._step_index, self._weights, self._staged_batches, snap.active_count)
