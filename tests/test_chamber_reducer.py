"""Tests for chamber_reducer 10^12 integer dyadic tree and exact retraction."""

from __future__ import annotations

import random
import unittest

from ebw_titanium_weld.chamber_reducer.contracts import (
    FIXED_SCALE,
    ChamberContribution,
    SpecVersionFenceError,
)
from ebw_titanium_weld.chamber_reducer.service import (
    ChamberDyadicReducer,
    dequantize_fixed,
    merge_shard_totals,
    quantize_fixed,
)


def _contrib(
    frame_id: str,
    vec: tuple[float, float, float],
    weight: float = 1.0,
    loss: float = 0.25,
    spec_version: int = 1,
    is_active: bool = True,
) -> ChamberContribution:
    return ChamberContribution(
        frame_id=frame_id,
        chamber_id="CH-VAC-01",
        spec_version=spec_version,
        vector=vec,
        weight=weight,
        scalar_loss=loss,
        is_active=is_active,
    )


class TestChamberReducer(unittest.TestCase):
    def test_quantize_and_dequantize_roundtrip_fixed_scale(self) -> None:
        self.assertEqual(quantize_fixed(0.0), 0)
        self.assertEqual(quantize_fixed(1.25), int(1.25 * FIXED_SCALE))
        self.assertAlmostEqual(dequantize_fixed(quantize_fixed(-0.123456789012)), -0.123456789012, places=12)

    def test_order_and_shuffle_invariance_exact_integer(self) -> None:
        items = [
            _contrib(f"C-{i:02d}", (1e-6 * i + 0.1, -0.3 * i + 1e-7, 100.0 if i == 0 else 1e-8), weight=0.75 + 0.05 * i)
            for i in range(16)
        ]
        shuffled = list(items)
        random.Random(42).shuffle(shuffled)

        reducer = ChamberDyadicReducer(dim=3, spec_version=1)
        t_orig = reducer.reduce_shard(items, shard_id="orig")
        t_shuf = reducer.reduce_shard(shuffled, shard_id="shuf")
        self.assertEqual(t_orig.scaled_vector_sum, t_shuf.scaled_vector_sum)
        self.assertEqual(t_orig.scaled_weight_sum, t_shuf.scaled_weight_sum)
        self.assertEqual(t_orig.scaled_loss_sum, t_shuf.scaled_loss_sum)
        self.assertEqual(t_orig.tree_digest, t_shuf.tree_digest)

    def test_single_micro_and_full_partition_equivalence(self) -> None:
        items = [
            _contrib(f"P-{i:02d}", (0.333333333333 * (i + 1), -0.142857142857 * i, 1e-9 * i), weight=0.9)
            for i in range(12)
        ]
        reducer = ChamberDyadicReducer(dim=3, spec_version=1)
        full = reducer.reduce_shard(items, shard_id="full")
        singles = [reducer.reduce_shard([x], shard_id=f"s-{i}") for i, x in enumerate(items)]
        micros = [reducer.reduce_shard(items[i : i + 4], shard_id=f"m-{i}") for i in range(0, 12, 4)]

        merged_single = merge_shard_totals(singles, shard_id="ms")
        merged_micro = merge_shard_totals(micros, shard_id="mm")
        self.assertEqual(full.scaled_vector_sum, merged_single.scaled_vector_sum)
        self.assertEqual(full.scaled_vector_sum, merged_micro.scaled_vector_sum)
        self.assertEqual(full.scaled_weight_sum, merged_single.scaled_weight_sum)
        self.assertEqual(full.mean_vector(), merged_micro.mean_vector())

    def test_padded_inactive_and_zero_weight_contribute_zero(self) -> None:
        active = [_contrib("A-1", (1.5, -2.5, 0.5), weight=0.8)]
        padded = active + [
            _contrib("PAD-1", (9999.0, -9999.0, 5000.0), weight=1.0, is_active=False),
            _contrib("PAD-2", (8888.0, 7777.0, 6666.0), weight=0.0, is_active=True),
        ]
        reducer = ChamberDyadicReducer(dim=3, spec_version=1)
        t_clean = reducer.reduce_shard(active, shard_id="clean")
        t_pad = reducer.reduce_shard(padded, shard_id="pad")
        self.assertEqual(t_clean.scaled_vector_sum, t_pad.scaled_vector_sum)
        self.assertEqual(t_clean.active_count, 1)
        self.assertEqual(t_pad.active_count, 1)

    def test_exact_integer_retraction_restores_bit_identical_state(self) -> None:
        reducer = ChamberDyadicReducer(dim=3, spec_version=1)
        b1 = reducer.reduce_shard([_contrib("B1-1", (1.2, 3.4, -0.5))], shard_id="b1")
        b2 = reducer.reduce_shard([_contrib("B2-1", (9.87654321, -4.321, 2.5))], shard_id="b2")

        snap_after_b1 = reducer.apply_shard("b1", b1)
        reducer.apply_shard("b2", b2)
        snap_after_retract = reducer.retract_batch("b2")
        self.assertEqual(snap_after_retract.scaled_vector_sum, snap_after_b1.scaled_vector_sum)
        self.assertEqual(snap_after_retract.scaled_weight_sum, snap_after_b1.scaled_weight_sum)
        self.assertEqual(snap_after_retract.scaled_loss_sum, snap_after_b1.scaled_loss_sum)
        self.assertEqual(snap_after_retract.state_digest, snap_after_b1.state_digest)

    def test_spec_version_fence_rejects_stale_shards(self) -> None:
        reducer = ChamberDyadicReducer(dim=3, spec_version=2)
        stale_item = _contrib("STALE-1", (1.0, 2.0, 3.0), spec_version=1)
        with self.assertRaises(SpecVersionFenceError):
            reducer.reduce_shard([stale_item], shard_id="stale")

    def test_rollback_reset_clears_accumulated_state_and_updates_fence(self) -> None:
        reducer = ChamberDyadicReducer(dim=3, spec_version=1)
        b1 = reducer.reduce_shard([_contrib("R-1", (5.0, 6.0, 7.0), spec_version=1)], shard_id="b1")
        reducer.apply_shard("b1", b1)
        snap = reducer.reset_for_rollback(target_spec_version=3)
        self.assertEqual(snap.spec_version, 3)
        self.assertEqual(snap.scaled_vector_sum, (0, 0, 0))
        self.assertEqual(snap.active_count, 0)
        with self.assertRaises(SpecVersionFenceError):
            reducer.apply_shard("b1-late", b1)


if __name__ == "__main__":
    unittest.main()
