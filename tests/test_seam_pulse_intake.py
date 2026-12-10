"""Tests for seam_pulse_intake causal cutoff, mask isolation, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from ebw_titanium_weld.seam_pulse_intake.contracts import IntakePolicy, SeamPulseFrame
from ebw_titanium_weld.seam_pulse_intake.service import (
    SeamPulseIntakeService,
    compute_active_digest,
)


def _make_frame(
    frame_id: str,
    chamber_id: str = "CH-VAC-01",
    station_mm: float = 10.0,
    pulse_ts_ms: int = 1000,
    is_tack_weld: bool = False,
    is_valid_arc: bool = True,
    beam_current_ma: float = 85.0,
) -> SeamPulseFrame:
    return SeamPulseFrame(
        frame_id=frame_id,
        chamber_id=chamber_id,
        pass_no=1,
        station_mm=station_mm,
        pulse_ts_ms=pulse_ts_ms,
        beam_current_ma=beam_current_ma,
        accel_voltage_kv=150.001,
        focus_coil_ma=615.0,
        travel_speed_mms=12.5,
        measured_depth_mm=18.4,
        target_depth_mm=18.5,
        spec_version=1,
        is_tack_weld=is_tack_weld,
        is_valid_arc=is_valid_arc,
        vapor_plume_index=0.2,
    )


class TestSeamPulseIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SeamPulseIntakeService()

    def test_causal_cutoff_rejects_future_timestamps(self) -> None:
        frames = [
            _make_frame("F-PAST", pulse_ts_ms=900),
            _make_frame("F-BOUND", pulse_ts_ms=1000),
            _make_frame("F-FUTURE", pulse_ts_ms=1001),
        ]
        res = self.svc.ingest(frames, policy=IntakePolicy(cutoff_ts_ms=1000))
        self.assertEqual([f.frame_id for f in res.active_frames], ["F-PAST", "F-BOUND"])
        self.assertEqual(res.rejected_count, 1)
        self.assertEqual(res.rejected[0].frame_id, "F-FUTURE")
        self.assertEqual(res.rejected[0].reason, "future_timestamp")

    def test_tack_weld_and_invalid_arc_padding_isolated(self) -> None:
        active = [_make_frame("F-01", station_mm=12.0), _make_frame("F-02", station_mm=24.0)]
        padded = active + [
            _make_frame("F-TACK", station_mm=0.0, is_tack_weld=True, beam_current_ma=20.0),
            _make_frame("F-OFF", station_mm=36.0, is_valid_arc=False, beam_current_ma=0.0),
        ]
        res_clean = self.svc.ingest(active)
        res_padded = self.svc.ingest(padded)
        self.assertEqual(res_padded.active_count, 2)
        self.assertEqual(res_padded.masked_count, 2)
        self.assertEqual(res_clean.active_digest, res_padded.active_digest)

    def test_canonical_ordering_and_digest_order_invariant(self) -> None:
        ordered = [
            _make_frame("F-A", chamber_id="CH-VAC-01", station_mm=10.0, pulse_ts_ms=100),
            _make_frame("F-B", chamber_id="CH-VAC-01", station_mm=20.0, pulse_ts_ms=200),
            _make_frame("F-C", chamber_id="CH-VAC-02", station_mm=5.0, pulse_ts_ms=150),
        ]
        reversed_frames = list(reversed(ordered))
        res_a = self.svc.ingest(ordered)
        res_b = self.svc.ingest(reversed_frames)
        self.assertEqual([f.frame_id for f in res_a.active_frames], ["F-A", "F-B", "F-C"])
        self.assertEqual(res_a.active_frames, res_b.active_frames)
        self.assertEqual(res_a.active_digest, compute_active_digest(reversed_frames))

    def test_duplicate_frame_id_exact_and_conflict_handling(self) -> None:
        f1 = _make_frame("F-DUP", beam_current_ma=85.0)
        f1_copy = _make_frame("F-DUP", beam_current_ma=85.0)
        f1_conflict = _make_frame("F-DUP", beam_current_ma=91.0)
        res = self.svc.ingest([f1, f1_copy, f1_conflict])
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.duplicate_count, 1)
        self.assertEqual(res.rejected_count, 1)
        self.assertEqual(res.rejected[0].reason, "duplicate_frame_conflict")

    def test_non_finite_and_invalid_physical_readings_rejected(self) -> None:
        bad_nan = _make_frame("F-NAN", beam_current_ma=math.nan)
        bad_neg_ts = _make_frame("F-NEG", pulse_ts_ms=-5)
        good = _make_frame("F-OK", pulse_ts_ms=50)
        res = self.svc.ingest([bad_nan, bad_neg_ts, good])
        self.assertEqual([f.frame_id for f in res.active_frames], ["F-OK"])
        reasons = {r.reason for r in res.rejected}
        self.assertIn("non_finite_beam_current_ma", reasons)
        self.assertIn("timestamp_below_min", reasons)

    def test_split_by_chamber_and_micro_batch_partitioning(self) -> None:
        frames = [
            _make_frame("F-1", chamber_id="CH-B", station_mm=20.0),
            _make_frame("F-2", chamber_id="CH-A", station_mm=10.0),
            _make_frame("F-3", chamber_id="CH-B", station_mm=10.0),
            _make_frame("F-4", chamber_id="CH-A", station_mm=20.0),
            _make_frame("F-5", chamber_id="CH-A", station_mm=30.0),
        ]
        grouped = self.svc.split_by_chamber(frames)
        self.assertEqual(list(grouped.keys()), ["CH-A", "CH-B"])
        self.assertEqual([f.frame_id for f in grouped["CH-A"]], ["F-2", "F-4", "F-5"])
        parts = self.svc.partition_micro_batches(frames, micro_batch_size=2)
        self.assertEqual([len(p) for p in parts], [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
