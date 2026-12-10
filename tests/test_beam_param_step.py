"""Tests for beam_param_step micro-batch accumulation, clipping, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from ebw_titanium_weld.beam_param_step.contracts import (
    BeamOptimizerConfig,
    GradientFenceError,
)
from ebw_titanium_weld.beam_param_step.service import (
    BeamParamStepService,
    clip_gradient_l2,
    compute_pass_decay_lr,
)
from ebw_titanium_weld.penetration_norm.contracts import NormalizedPulse


def _norm_pulse(
    frame_id: str,
    features: tuple[float, float, float, float, float],
    depth: float,
    weight: float = 1.0,
    spec_version: int = 1,
    is_active: bool = True,
) -> NormalizedPulse:
    return NormalizedPulse(
        frame_id=frame_id,
        chamber_id="CH-VAC-01",
        spec_version=spec_version,
        features=features,
        measured_depth_mm=depth,
        target_depth_mm=18.5,
        arc_confidence_weight=weight,
        is_active=is_active,
    )


class TestBeamParamStep(unittest.TestCase):
    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        pulses = [
            _norm_pulse(f"G-{i}", (1.0, 0.2 * i - 0.5, -0.1 * i, 0.3, -0.2), 18.2 + 0.15 * i)
            for i in range(8)
        ]
        cfg = BeamOptimizerConfig(base_lr=0.05, clip_norm=5.0, l2_reg=1e-3)
        full_svc = BeamParamStepService(config=cfg, spec_version=1)
        full_svc.stage_micro_batch(pulses, "full")
        full_res = full_svc.commit_accumulated_step()

        mb_svc = BeamParamStepService(config=cfg, spec_version=1)
        mb_svc.stage_micro_batch(pulses[:3], "mb-1")
        mb_svc.stage_micro_batch(pulses[3:6], "mb-2")
        mb_svc.stage_micro_batch(pulses[6:], "mb-3")
        mb_res = mb_svc.commit_accumulated_step()

        self.assertEqual(full_res.scaled_grad_sum, mb_res.scaled_grad_sum)
        self.assertEqual(full_res.updated_weights, mb_res.updated_weights)
        self.assertAlmostEqual(full_res.mean_loss, mb_res.mean_loss, places=12)

    def test_l2_gradient_clipping_bounds_norm_and_handles_zero(self) -> None:
        clipped, raw_n, clip_n, was_clipped = clip_gradient_l2((30.0, 40.0, 0.0, 0.0, 0.0), clip_norm=5.0)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_n, 50.0, places=12)
        self.assertAlmostEqual(clip_n, 5.0, places=12)
        self.assertAlmostEqual(clipped[0], 3.0, places=12)
        self.assertAlmostEqual(clipped[1], 4.0, places=12)

        zero_c, z_raw, z_clip, z_flag = clip_gradient_l2((0.0, 0.0, 0.0, 0.0, 0.0), clip_norm=5.0)
        self.assertFalse(z_flag)
        self.assertEqual(z_raw, 0.0)
        self.assertEqual(z_clip, 0.0)
        self.assertEqual(zero_c, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_pass_decay_schedule_monotonic_with_floor(self) -> None:
        cfg = BeamOptimizerConfig(base_lr=0.1, decay_rate=0.5, min_lr=0.01)
        lrs = [compute_pass_decay_lr(cfg, s) for s in (0, 1, 2, 10, 500)]
        self.assertEqual(lrs[0], 0.1)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])
        self.assertEqual(lrs[-1], 0.01)

    def test_spec_version_fence_rejects_stale_micro_batch(self) -> None:
        svc = BeamParamStepService(spec_version=2)
        stale = [_norm_pulse("STALE-G", (1.0, 0.1, 0.2, 0.3, 0.4), 18.5, spec_version=1)]
        with self.assertRaises(GradientFenceError):
            svc.stage_micro_batch(stale, "stale-mb")

    def test_rollback_wipes_staged_micro_batch_gradients(self) -> None:
        svc = BeamParamStepService(spec_version=1)
        pulses = [_norm_pulse("S-1", (1.0, 1.0, 0.0, 0.0, 0.0), 21.0, spec_version=1)]
        svc.stage_micro_batch(pulses, "pending-before-rollback")
        self.assertEqual(svc.state().staged_active_frames, 1)

        restored = svc.rollback_to_state(
            target_spec_version=3,
            weights=(18.0, 0.0, 0.0, 0.0, 0.0),
            step_index=0,
        )
        self.assertEqual(restored.staged_micro_batches, 0)
        self.assertEqual(restored.staged_active_frames, 0)
        step_after = svc.commit_accumulated_step()
        self.assertEqual(step_after.active_frames, 0)
        self.assertEqual(step_after.updated_weights, (18.0, 0.0, 0.0, 0.0, 0.0))

    def test_masked_and_zero_weight_pulses_produce_noop_step(self) -> None:
        svc = BeamParamStepService(spec_version=1)
        before = svc.weights
        pulses = [
            _norm_pulse("M-1", (1.0, 2.0, 3.0, 4.0, 5.0), 30.0, weight=1.0, is_active=False),
            _norm_pulse("M-2", (1.0, 2.0, 3.0, 4.0, 5.0), 30.0, weight=0.0, is_active=True),
        ]
        svc.stage_micro_batch(pulses, "masked-only")
        res = svc.commit_accumulated_step()
        self.assertEqual(res.active_frames, 0)
        self.assertEqual(res.updated_weights, before)
        self.assertTrue(all(math.isfinite(w) for w in res.updated_weights))


if __name__ == "__main__":
    unittest.main()
