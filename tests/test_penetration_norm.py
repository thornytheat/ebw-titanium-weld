"""Tests for penetration_norm shifted moments, guards, and extreme arc weights."""

from __future__ import annotations

import math
import unittest

from ebw_titanium_weld.penetration_norm.service import (
    PenetrationNormService,
    compute_channel_moment,
    merge_channel_moments,
    stable_arc_weights,
)
from ebw_titanium_weld.seam_pulse_intake.contracts import SeamPulseFrame


def _pulse(
    frame_id: str,
    voltage_kv: float = 150.001,
    current_ma: float = 85.0,
    plume: float = 0.2,
    is_tack: bool = False,
) -> SeamPulseFrame:
    return SeamPulseFrame(
        frame_id=frame_id,
        chamber_id="CH-VAC-01",
        pass_no=1,
        station_mm=10.0,
        pulse_ts_ms=1000,
        beam_current_ma=current_ma,
        accel_voltage_kv=voltage_kv,
        focus_coil_ma=615.0,
        travel_speed_mms=12.5,
        measured_depth_mm=18.5,
        target_depth_mm=18.5,
        spec_version=1,
        is_tack_weld=is_tack,
        is_valid_arc=True,
        vapor_plume_index=plume,
    )


class TestPenetrationNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PenetrationNormService()

    def test_large_offset_catastrophic_cancellation_safe(self) -> None:
        base = 1.0e8
        values = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        moment = compute_channel_moment("accel_voltage_kv", values)
        self.assertAlmostEqual(moment.mean, base + 2.5, places=6)
        self.assertAlmostEqual(moment.variance, 1.25, places=12)
        self.assertFalse(moment.is_zero_variance)

    def test_shard_moment_merge_matches_full_pass(self) -> None:
        base = 1.0e7
        vals = [base + 0.1, base + 0.4, base + 0.9, base + 1.6, base + 2.5, base + 3.6]
        full = compute_channel_moment("accel_voltage_kv", vals)
        left = compute_channel_moment("accel_voltage_kv", vals[:2])
        right = compute_channel_moment("accel_voltage_kv", vals[2:])
        merged = merge_channel_moments(right, left)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=12)
        self.assertAlmostEqual(merged.variance, full.variance, places=12)

    def test_zero_variance_channel_produces_zero_zscore_without_nan(self) -> None:
        frames = [
            _pulse("Z-1", voltage_kv=150.0, current_ma=85.0),
            _pulse("Z-2", voltage_kv=150.0, current_ma=85.0),
            _pulse("Z-3", voltage_kv=150.0, current_ma=85.0),
        ]
        stats = self.svc.fit_stats(frames)
        self.assertIn("accel_voltage_kv", stats.zero_variance_channels)
        normed = self.svc.transform_frames(frames, stats)
        for pulse in normed:
            self.assertEqual(pulse.features, (1.0, 0.0, 0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(x) for x in pulse.features))

    def test_empty_pass_and_all_masked_frames_guarded(self) -> None:
        empty_stats = self.svc.fit_stats(())
        self.assertTrue(empty_stats.is_empty)
        self.assertEqual(empty_stats.active_count, 0)

        only_tack = [_pulse("T-1", is_tack=True), _pulse("T-2", is_tack=True)]
        tack_stats = self.svc.fit_stats(only_tack)
        self.assertTrue(tack_stats.is_empty)
        self.assertEqual(tack_stats.masked_skipped, 2)
        normed = self.svc.transform_frames(only_tack, tack_stats)
        self.assertTrue(all(not p.is_active and p.arc_confidence_weight == 0.0 for p in normed))

    def test_masked_tack_weld_zero_contribution_to_stats(self) -> None:
        clean = [_pulse("A-1", current_ma=80.0), _pulse("A-2", current_ma=90.0)]
        padded = clean + [_pulse("TACK-EXTREME", current_ma=400.0, is_tack=True)]
        s_clean = self.svc.fit_stats(clean)
        s_padded = self.svc.fit_stats(padded)
        self.assertEqual(s_clean.active_count, s_padded.active_count)
        self.assertEqual(
            s_clean.moments["beam_current_ma"].mean,
            s_padded.moments["beam_current_ma"].mean,
        )
        self.assertEqual(
            s_clean.moments["beam_current_ma"].variance,
            s_padded.moments["beam_current_ma"].variance,
        )

    def test_extreme_arc_scores_overflow_and_underflow_safe(self) -> None:
        high_weights = stable_arc_weights([10000.0, 9999.0, 9998.0])
        self.assertAlmostEqual(sum(high_weights), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in high_weights))

        low_weights = stable_arc_weights([-10000.0, -10001.0, -25000.0])
        self.assertAlmostEqual(sum(low_weights), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) for w in low_weights))
        self.assertGreater(low_weights[0], low_weights[1])
        self.assertEqual(low_weights[2], 0.0)


if __name__ == "__main__":
    unittest.main()
