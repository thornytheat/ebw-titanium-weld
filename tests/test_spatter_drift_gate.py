"""Tests for spatter_drift_gate outlier attenuation, quarantine, and thermal weights."""

from __future__ import annotations

import math
import unittest

from ebw_titanium_weld.seam_pulse_intake.contracts import SeamPulseFrame
from ebw_titanium_weld.spatter_drift_gate.contracts import (
    SpatterGateConfig,
    StaleSpecVersionError,
)
from ebw_titanium_weld.spatter_drift_gate.service import (
    SpatterDriftGateService,
    attenuate_plume_weight,
    normalize_thermal_spike_weights,
)


def _frame(
    frame_id: str,
    plume: float = 0.2,
    depth: float = 18.5,
    target: float = 18.5,
    spec_version: int = 1,
    chamber_id: str = "CH-VAC-01",
) -> SeamPulseFrame:
    return SeamPulseFrame(
        frame_id=frame_id,
        chamber_id=chamber_id,
        pass_no=1,
        station_mm=15.0,
        pulse_ts_ms=2000,
        beam_current_ma=85.0,
        accel_voltage_kv=150.002,
        focus_coil_ma=615.0,
        travel_speed_mms=12.5,
        measured_depth_mm=depth,
        target_depth_mm=target,
        spec_version=spec_version,
        is_tack_weld=False,
        is_valid_arc=True,
        vapor_plume_index=plume,
    )


class TestSpatterDriftGate(unittest.TestCase):
    def test_severe_vapor_plume_and_depth_excursion_quarantined(self) -> None:
        gate = SpatterDriftGateService(active_spec_version=1)
        frames = [
            _frame("NORM-1", plume=0.3, depth=18.6),
            _frame("SPATTER-1", plume=4.2, depth=18.7),
            _frame("EXCUR-1", plume=0.4, depth=23.0, target=18.5),
        ]
        dec = gate.evaluate_frames(frames)
        self.assertEqual(dec.frame_weights["NORM-1"], 1.0)
        self.assertEqual(dec.frame_weights["SPATTER-1"], 0.0)
        self.assertEqual(dec.frame_weights["EXCUR-1"], 0.0)
        self.assertEqual(dec.quarantined_count, 2)
        reasons = {q.frame_id: q.reason for q in dec.quarantined}
        self.assertEqual(reasons["SPATTER-1"], "severe_vapor_plume_spatter")
        self.assertEqual(reasons["EXCUR-1"], "extreme_penetration_excursion")

    def test_moderate_plume_attenuated_monotonically(self) -> None:
        cfg = SpatterGateConfig(attenuation_plume_start=0.8, quarantine_plume_threshold=3.5)
        w_clean = attenuate_plume_weight(0.5, cfg)
        w_mild = attenuate_plume_weight(1.4, cfg)
        w_strong = attenuate_plume_weight(2.6, cfg)
        w_severe = attenuate_plume_weight(3.5, cfg)
        self.assertEqual(w_clean, 1.0)
        self.assertGreater(w_clean, w_mild)
        self.assertGreater(w_mild, w_strong)
        self.assertGreater(w_strong, 0.0)
        self.assertEqual(w_severe, 0.0)

    def test_extreme_thermal_logits_overflow_and_underflow_safe(self) -> None:
        huge = normalize_thermal_spike_weights([50000.0, 49999.0, 49998.0])
        self.assertAlmostEqual(sum(huge), 1.0, places=12)
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in huge))

        tiny = normalize_thermal_spike_weights([-50000.0, -50001.0, -90000.0])
        self.assertAlmostEqual(sum(tiny), 1.0, places=12)
        self.assertTrue(all(math.isfinite(x) for x in tiny))
        self.assertEqual(tiny[2], 0.0)

    def test_strict_spec_fence_rejects_stale_spec_version(self) -> None:
        gate = SpatterDriftGateService(active_spec_version=3)
        with self.assertRaises(StaleSpecVersionError):
            gate.evaluate_frames([_frame("OLD-1", spec_version=2)])

    def test_non_strict_fence_zeroes_stale_frames_and_records_ids(self) -> None:
        cfg = SpatterGateConfig(strict_spec_fence=False)
        gate = SpatterDriftGateService(config=cfg, active_spec_version=2)
        dec = gate.evaluate_frames([
            _frame("CUR-1", spec_version=2),
            _frame("STALE-1", spec_version=1),
        ])
        self.assertEqual(dec.frame_weights["CUR-1"], 1.0)
        self.assertEqual(dec.frame_weights["STALE-1"], 0.0)
        self.assertEqual(dec.stale_rejected_ids, ("STALE-1",))

    def test_sync_spec_version_clears_drift_history_and_scores_chambers(self) -> None:
        gate = SpatterDriftGateService(active_spec_version=1)
        gate.evaluate_frames([_frame("Q-1", plume=4.5, chamber_id="CH-VAC-02")])
        self.assertEqual(gate.chamber_quarantine_counts["CH-VAC-02"], 1)

        gate.sync_spec_version(4)
        self.assertEqual(gate.active_spec_version, 4)
        self.assertEqual(gate.chamber_quarantine_counts, {})

        chamber_w = gate.score_chamber_outlier_weights({
            "CH-VAC-01": 0.2,
            "CH-VAC-02": 1200.0,
            "CH-VAC-03": 0.5,
        })
        self.assertAlmostEqual(sum(chamber_w.values()), 1.0, places=12)
        self.assertGreater(chamber_w["CH-VAC-01"], chamber_w["CH-VAC-03"])
        self.assertEqual(chamber_w["CH-VAC-02"], 0.0)


if __name__ == "__main__":
    unittest.main()
