"""Data contracts for SQLite WAL weld checkpoints, specs, retraction, and rollback."""

from __future__ import annotations

from dataclasses import dataclass

from ebw_titanium_weld.chamber_reducer.contracts import ChamberShardTotals


class ConcurrencyConflictError(RuntimeError):
    """Raised when optimistic version check fails inside BEGIN IMMEDIATE."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch_key is reused with a different payload digest."""


@dataclass(frozen=True)
class WeldSpecRecord:
    """Versioned titanium weld specification metadata stored in SQLite."""

    spec_version: int
    revision: int
    status: str
    step_index: int
    weights: tuple[float, ...]
    note: str
    created_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "revision": self.revision,
            "status": self.status,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "note": self.note,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class SeamCheckpointRecord:
    """Committed or retracted seam micro-batch checkpoint entry."""

    batch_key: str
    spec_version: int
    revision: int
    step_index: int
    status: str
    payload_digest: str
    active_frames: int
    mean_loss: float
    weights_before: tuple[float, ...]
    weights_after: tuple[float, ...]
    shard_totals: ChamberShardTotals
    created_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "spec_version": self.spec_version,
            "revision": self.revision,
            "step_index": self.step_index,
            "status": self.status,
            "payload_digest": self.payload_digest,
            "active_frames": self.active_frames,
            "mean_loss": self.mean_loss,
            "weights_before": list(self.weights_before),
            "weights_after": list(self.weights_after),
            "shard_totals": self.shard_totals.to_dict(),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CommitOutcome:
    """Result of committing a seam batch into the journal."""

    checkpoint: SeamCheckpointRecord
    was_duplicate: bool
    active_spec_version: int
    active_revision: int


@dataclass(frozen=True)
class RetractionOutcome:
    """Result of retracting a late or defective seam pass batch."""

    batch_key: str
    already_retracted: bool
    retracted_shard: ChamberShardTotals
    restored_weights: tuple[float, ...]
    restored_step_index: int
    active_spec_version: int
    active_revision: int


@dataclass(frozen=True)
class RollbackDirective:
    """State reset directive emitted to isolate downstream accumulators after rollback."""

    from_spec_version: int
    target_spec_version: int
    active_spec_version: int
    active_revision: int
    restored_weights: tuple[float, ...]
    restored_step_index: int
    restored_totals: ChamberShardTotals | None
    invalidated_batch_keys: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "from_spec_version": self.from_spec_version,
            "target_spec_version": self.target_spec_version,
            "active_spec_version": self.active_spec_version,
            "active_revision": self.active_revision,
            "restored_weights": list(self.restored_weights),
            "restored_step_index": self.restored_step_index,
            "invalidated_batch_keys": list(self.invalidated_batch_keys),
            "reason": self.reason,
        }
