"""Fixed-scale 10^12 integer dyadic-tree reduction and exact retraction undo."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import math
from typing import Sequence

from .contracts import (
    FIXED_SCALE,
    ChamberAccumulatorSnapshot,
    ChamberContribution,
    ChamberShardTotals,
    SpecVersionFenceError,
)

_SCALE_DECIMAL = Decimal(FIXED_SCALE)
_ONE_UNIT = Decimal(1)


def quantize_fixed(value: float) -> int:
    """Convert a finite float to an exact 10^12-scaled integer using round-half-even."""
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if value == 0.0:
        return 0
    return int((Decimal(str(value)) * _SCALE_DECIMAL).quantize(_ONE_UNIT, rounding=ROUND_HALF_EVEN))


def dequantize_fixed(scaled_int: int) -> float:
    """Convert an exact 10^12-scaled integer back to Python float."""
    return scaled_int / FIXED_SCALE


def _sha256_ascii(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _state_digest(spec_version: int, vec: tuple[int, ...], weight: int, loss: int, count: int) -> str:
    return _sha256_ascii(f"v{spec_version}|{count}|{vec}|{weight}|{loss}")


def merge_shard_totals(shards: Sequence[ChamberShardTotals], shard_id: str = "merged") -> ChamberShardTotals:
    """Merge multiple ChamberShardTotals with exact associative integer addition."""
    if not shards:
        raise ValueError("cannot merge an empty shard sequence")
    spec_v, dim = shards[0].spec_version, shards[0].dim
    for shard in shards[1:]:
        if shard.spec_version != spec_v:
            raise SpecVersionFenceError(f"shard spec_version mismatch: {shard.spec_version} != {spec_v}")
        if shard.dim != dim:
            raise ValueError(f"shard dimension mismatch: {shard.dim} != {dim}")

    vec_acc = [0] * dim
    weight_acc = loss_acc = active_acc = 0
    for shard in sorted(shards, key=lambda s: (s.shard_id, s.tree_digest)):
        for i, val in enumerate(shard.scaled_vector_sum):
            vec_acc[i] += val
        weight_acc += shard.scaled_weight_sum
        loss_acc += shard.scaled_loss_sum
        active_acc += shard.active_count
    vec_t = tuple(vec_acc)
    return ChamberShardTotals(shard_id, spec_v, dim, active_acc, vec_t, weight_acc, loss_acc, _state_digest(spec_v, vec_t, weight_acc, loss_acc, active_acc))


class ChamberDyadicReducer:
    """Exact 10^12 integer dyadic-tree reducer with batch retraction and rollback fencing."""

    def __init__(self, dim: int, spec_version: int = 1) -> None:
        if dim < 1 or spec_version < 1:
            raise ValueError("dim and spec_version must be >= 1")
        self._dim = dim
        self._spec_version = spec_version
        self._vec_sum: list[int] = [0] * dim
        self._weight_sum = 0
        self._loss_sum = 0
        self._active_count = 0
        self._applied_batches: dict[str, ChamberShardTotals] = {}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def spec_version(self) -> int:
        return self._spec_version

    def reduce_shard(
        self,
        contributions: Sequence[ChamberContribution],
        shard_id: str,
        expected_spec_version: int | None = None,
    ) -> ChamberShardTotals:
        """Reduce contributions through a canonical balanced dyadic integer tree."""
        target_spec = self._spec_version if expected_spec_version is None else expected_spec_version
        leaves: list[tuple[str, tuple[int, ...], int, int, str]] = []
        for item in contributions:
            if item.spec_version != target_spec:
                raise SpecVersionFenceError(f"{item.frame_id} spec v{item.spec_version} != v{target_spec}")
            if len(item.vector) != self._dim:
                raise ValueError(f"{item.frame_id} dim {len(item.vector)} != {self._dim}")
            if not item.is_active or item.weight <= 0.0:
                continue
            q_w = quantize_fixed(item.weight)
            if q_w <= 0:
                continue
            q_v = tuple(quantize_fixed(v * item.weight) for v in item.vector)
            q_l = quantize_fixed(item.scalar_loss * item.weight)
            leaves.append((item.frame_id, q_v, q_w, q_l, _sha256_ascii(f"leaf|{item.frame_id}|{q_v}|{q_w}|{q_l}")))

        leaves.sort(key=lambda leaf: leaf[0])
        if not leaves:
            z_vec = tuple(0 for _ in range(self._dim))
            return ChamberShardTotals(shard_id, target_spec, self._dim, 0, z_vec, 0, 0, _state_digest(target_spec, z_vec, 0, 0, 0))

        level = [(v, w, l, h) for _, v, w, l, h in leaves]
        while len(level) > 1:
            nxt: list[tuple[tuple[int, ...], int, int, str]] = []
            for idx in range(0, len(level), 2):
                if idx + 1 < len(level):
                    lv, lw, ll, lh = level[idx]
                    rv, rw, rl, rh = level[idx + 1]
                    mv = tuple(lv[d] + rv[d] for d in range(self._dim))
                    mw, ml = lw + rw, ll + rl
                    nxt.append((mv, mw, ml, _sha256_ascii(f"{lh}|{rh}|{mv}|{mw}|{ml}")))
                else:
                    nxt.append(level[idx])
            level = nxt

        r_vec, r_w, r_l, r_h = level[0]
        return ChamberShardTotals(shard_id, target_spec, self._dim, len(leaves), r_vec, r_w, r_l, r_h)

    def apply_shard(self, batch_key: str, shard: ChamberShardTotals) -> ChamberAccumulatorSnapshot:
        """Apply an exact shard total into the running accumulator under spec fencing."""
        if shard.spec_version != self._spec_version:
            raise SpecVersionFenceError(f"shard v{shard.spec_version} != reducer v{self._spec_version}")
        if shard.dim != self._dim:
            raise ValueError(f"shard dim {shard.dim} != reducer dim {self._dim}")
        if batch_key in self._applied_batches:
            return self.snapshot()
        for d in range(self._dim):
            self._vec_sum[d] += shard.scaled_vector_sum[d]
        self._weight_sum += shard.scaled_weight_sum
        self._loss_sum += shard.scaled_loss_sum
        self._active_count += shard.active_count
        self._applied_batches[batch_key] = shard
        return self.snapshot()

    def retract_batch(self, batch_key: str, explicit_shard: ChamberShardTotals | None = None) -> ChamberAccumulatorSnapshot:
        """Subtract a previously committed shard's exact integer totals for bit-exact undo."""
        shard = self._applied_batches.pop(batch_key, explicit_shard)
        if shard is None:
            raise KeyError(f"batch_key not found for retraction: {batch_key}")
        if shard.dim != self._dim:
            raise ValueError(f"retraction shard dim {shard.dim} != reducer dim {self._dim}")
        for d in range(self._dim):
            self._vec_sum[d] -= shard.scaled_vector_sum[d]
        self._weight_sum -= shard.scaled_weight_sum
        self._loss_sum -= shard.scaled_loss_sum
        self._active_count -= shard.active_count
        return self.snapshot()

    def reset_for_rollback(
        self,
        target_spec_version: int,
        restored_totals: ChamberShardTotals | None = None,
    ) -> ChamberAccumulatorSnapshot:
        """Clear stale staged totals and fence accumulator to the rolled-back spec version."""
        if target_spec_version < 1:
            raise ValueError("target_spec_version must be >= 1")
        self._spec_version = target_spec_version
        self._applied_batches.clear()
        if restored_totals is None:
            self._vec_sum, self._weight_sum, self._loss_sum, self._active_count = [0] * self._dim, 0, 0, 0
        else:
            if restored_totals.dim != self._dim:
                raise ValueError("restored_totals dim mismatch")
            self._vec_sum = list(restored_totals.scaled_vector_sum)
            self._weight_sum = restored_totals.scaled_weight_sum
            self._loss_sum = restored_totals.scaled_loss_sum
            self._active_count = restored_totals.active_count
        return self.snapshot()

    def snapshot(self) -> ChamberAccumulatorSnapshot:
        vec_t = tuple(self._vec_sum)
        return ChamberAccumulatorSnapshot(
            self._spec_version, self._dim, self._active_count, vec_t, self._weight_sum, self._loss_sum,
            tuple(sorted(self._applied_batches.keys())),
            _state_digest(self._spec_version, vec_t, self._weight_sum, self._loss_sum, self._active_count),
        )
