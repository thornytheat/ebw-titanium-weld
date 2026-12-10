"""Tests for bead_parity_bench 6-mode equivalence, fault replay, and memory probe."""

from __future__ import annotations

import unittest

from ebw_titanium_weld.bead_parity_bench.service import (
    BeadParityBenchService,
    generate_synthetic_weld_frames,
)


class TestBeadParityBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = BeadParityBenchService()

    def test_synthetic_generator_is_deterministic_across_chambers(self) -> None:
        a = generate_synthetic_weld_frames(count=18, spec_version=1, seed=9805)
        b = generate_synthetic_weld_frames(count=18, spec_version=1, seed=9805)
        self.assertEqual(a, b)
        self.assertEqual({f.chamber_id for f in a}, {"CH-VAC-01", "CH-VAC-02", "CH-VAC-03"})

    def test_six_mode_parity_exact_integer_and_weight_equivalence(self) -> None:
        frames = generate_synthetic_weld_frames(count=24, spec_version=1, seed=9805)
        report = self.bench.run_parity_probe(base_frames=frames, micro_batch_size=4)
        self.assertTrue(report.all_modes_equivalent)
        self.assertEqual(report.max_scaled_int_diff, 0)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        mode_names = [m.mode for m in report.modes]
        self.assertEqual(
            mode_names,
            ["full", "single", "micro", "shuffled", "multi_chamber", "padded"],
        )

    def test_parity_holds_under_odd_micro_batch_sizes(self) -> None:
        frames = generate_synthetic_weld_frames(count=19, spec_version=2, seed=404)
        report = self.bench.run_parity_probe(base_frames=frames, micro_batch_size=3)
        self.assertTrue(report.all_modes_equivalent)
        self.assertEqual(report.max_scaled_int_diff, 0)

    def test_fault_replay_verifies_all_isolation_invariants(self) -> None:
        replay = self.bench.run_fault_replay()
        self.assertTrue(replay.parity.all_modes_equivalent)
        self.assertTrue(replay.stale_spec_rejected)
        self.assertTrue(replay.idempotent_replay_detected)
        self.assertTrue(replay.retraction_bit_exact)
        self.assertTrue(replay.rollback_isolated_downstream)
        self.assertTrue(replay.all_checks_passed)

    def test_tracemalloc_memory_benchmark_reports_linear_memory(self) -> None:
        report = self.bench.run_memory_benchmark(items=120, batches=6)
        self.assertEqual(report.items, 120)
        self.assertEqual(report.batches, 6)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kb, 0.0)
        self.assertGreaterEqual(report.p95_ms, report.p50_ms)
        self.assertTrue(report.linear_memory_ok)

    def test_memory_benchmark_validates_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.bench.run_memory_benchmark(items=5, batches=2)
        with self.assertRaises(ValueError):
            self.bench.run_memory_benchmark(items=50, batches=0)


if __name__ == "__main__":
    unittest.main()
