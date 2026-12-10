"""Data contracts for fixed-scale 10^12 integer dyadic chamber reduction."""

from __future__ import annotations

from dataclasses import dataclass

FIXED_SCALE: int = 10**12


class SpecVersionFenceError(ValueError):
    """Raised when a chamber contribution carries a stale or mismatched spec version."""


@dataclass(frozen=True)
class ChamberContribution:
    """Single active or masked pulse contribution ready for integer quantization."""

    frame_id: str
    chamber_id: str
    spec_version: int
    vector: tuple[float, ...]
    weight: float
    scalar_loss: float
    is_active: bool = True


@dataclass(frozen=True)
class ChamberShardTotals:
    """Exact 10^12-scaled integer totals produced by dyadic tree reduction."""

    shard_id: str
    spec_version: int
    dim: int
    active_count: int
    scaled_vector_sum: tuple[int, ...]
    scaled_weight_sum: int
    scaled_loss_sum: int
    tree_digest: str

    def mean_vector(self) -> tuple[float, ...]:
        if self.scaled_weight_sum <= 0:
            return tuple(0.0 for _ in range(self.dim))
        return tuple(v / self.scaled_weight_sum for v in self.scaled_vector_sum)

    def float_vector_sum(self) -> tuple[float, ...]:
        return tuple(v / FIXED_SCALE for v in self.scaled_vector_sum)

    def mean_loss(self) -> float:
        if self.scaled_weight_sum <= 0:
            return 0.0
        return self.scaled_loss_sum / self.scaled_weight_sum

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "spec_version": self.spec_version,
            "dim": self.dim,
            "active_count": self.active_count,
            "scaled_vector_sum": list(self.scaled_vector_sum),
            "scaled_weight_sum": self.scaled_weight_sum,
            "scaled_loss_sum": self.scaled_loss_sum,
            "tree_digest": self.tree_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ChamberShardTotals":
        raw_vec = data["scaled_vector_sum"]
        assert isinstance(raw_vec, list)
        return cls(
            shard_id=str(data["shard_id"]),
            spec_version=int(data["spec_version"]),
            dim=int(data["dim"]),
            active_count=int(data["active_count"]),
            scaled_vector_sum=tuple(int(v) for v in raw_vec),
            scaled_weight_sum=int(data["scaled_weight_sum"]),
            scaled_loss_sum=int(data["scaled_loss_sum"]),
            tree_digest=str(data["tree_digest"]),
        )


@dataclass(frozen=True)
class ChamberAccumulatorSnapshot:
    """Point-in-time exact state of the multi-chamber integer accumulator."""

    spec_version: int
    dim: int
    active_count: int
    scaled_vector_sum: tuple[int, ...]
    scaled_weight_sum: int
    scaled_loss_sum: int
    committed_keys: tuple[str, ...]
    state_digest: str

    def mean_vector(self) -> tuple[float, ...]:
        if self.scaled_weight_sum <= 0:
            return tuple(0.0 for _ in range(self.dim))
        return tuple(v / self.scaled_weight_sum for v in self.scaled_vector_sum)

    def mean_loss(self) -> float:
        if self.scaled_weight_sum <= 0:
            return 0.0
        return self.scaled_loss_sum / self.scaled_weight_sum
