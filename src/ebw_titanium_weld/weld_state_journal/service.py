"""SQLite WAL checkpoint journal with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
import threading
from typing import Sequence

from ebw_titanium_weld.beam_param_step.contracts import DEFAULT_PARAM_DIM
from ebw_titanium_weld.chamber_reducer.contracts import ChamberShardTotals
from ebw_titanium_weld.spatter_drift_gate.contracts import QuarantineRecord

from .contracts import (
    CommitOutcome,
    ConcurrencyConflictError,
    IdempotencyConflictError,
    RetractionOutcome,
    RollbackDirective,
    SeamCheckpointRecord,
    WeldSpecRecord,
)

_DDL_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS weld_spec_versions ("
    "spec_version INTEGER PRIMARY KEY, revision INTEGER NOT NULL, status TEXT NOT NULL, "
    "step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, note TEXT NOT NULL, created_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS seam_checkpoints ("
    "batch_key TEXT PRIMARY KEY, spec_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, status TEXT NOT NULL, payload_digest TEXT NOT NULL, "
    "active_frames INTEGER NOT NULL, mean_loss REAL NOT NULL, weights_before_json TEXT NOT NULL, "
    "weights_after_json TEXT NOT NULL, shard_totals_json TEXT NOT NULL, "
    "retract_reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS spatter_quarantine ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, frame_id TEXT NOT NULL, "
    "chamber_id TEXT NOT NULL, spec_version INTEGER NOT NULL, vapor_plume_index REAL NOT NULL, "
    "depth_delta_mm REAL NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL)",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class WeldStateJournalService:
    """Persists titanium weld specs, seam checkpoints, and spatter quarantine in SQLite WAL."""

    def __init__(self, db_path: str = ":memory:", initial_weights: Sequence[float] | None = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._init_schema(initial_weights)

    def _begin_immediate(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _safe_rollback(self) -> None:
        if self._conn.in_transaction:
            self._conn.execute("ROLLBACK")

    def _init_schema(self, initial_weights: Sequence[float] | None) -> None:
        default_w = tuple(float(v) for v in initial_weights) if initial_weights is not None else (
            (18.0,) + (0.0,) * (DEFAULT_PARAM_DIM - 1)
        )
        with self._lock:
            self._begin_immediate()
            try:
                for stmt in _DDL_STATEMENTS:
                    self._conn.execute(stmt)
                cnt = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM weld_spec_versions").fetchone()["cnt"])
                if cnt == 0:
                    self._conn.execute(
                        "INSERT INTO weld_spec_versions (spec_version, revision, status, step_index, weights_json, note, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (1, 0, "ACTIVE", 0, json.dumps(list(default_w)), "initial_spec", _utc_now()),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._safe_rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_spec(self, row: sqlite3.Row) -> WeldSpecRecord:
        return WeldSpecRecord(
            spec_version=int(row["spec_version"]),
            revision=int(row["revision"]),
            status=str(row["status"]),
            step_index=int(row["step_index"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            note=str(row["note"]),
            created_at=str(row["created_at"]),
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> SeamCheckpointRecord:
        return SeamCheckpointRecord(
            batch_key=str(row["batch_key"]),
            spec_version=int(row["spec_version"]),
            revision=int(row["revision"]),
            step_index=int(row["step_index"]),
            status=str(row["status"]),
            payload_digest=str(row["payload_digest"]),
            active_frames=int(row["active_frames"]),
            mean_loss=float(row["mean_loss"]),
            weights_before=tuple(float(v) for v in json.loads(row["weights_before_json"])),
            weights_after=tuple(float(v) for v in json.loads(row["weights_after_json"])),
            shard_totals=ChamberShardTotals.from_dict(json.loads(row["shard_totals_json"])),
            created_at=str(row["created_at"]),
        )

    def _active_spec_unlocked(self) -> WeldSpecRecord:
        row = self._conn.execute(
            "SELECT * FROM weld_spec_versions WHERE status = 'ACTIVE' ORDER BY spec_version DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("no ACTIVE weld spec version found")
        return self._row_to_spec(row)

    def get_active_spec(self) -> WeldSpecRecord:
        with self._lock:
            return self._active_spec_unlocked()

    def list_specs(self) -> tuple[WeldSpecRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM weld_spec_versions ORDER BY spec_version ASC").fetchall()
            return tuple(self._row_to_spec(r) for r in rows)

    def list_checkpoints(self, spec_version: int | None = None) -> tuple[SeamCheckpointRecord, ...]:
        with self._lock:
            if spec_version is None:
                rows = self._conn.execute("SELECT * FROM seam_checkpoints ORDER BY revision ASC, batch_key ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM seam_checkpoints WHERE spec_version = ? ORDER BY revision ASC, batch_key ASC",
                    (spec_version,),
                ).fetchall()
            return tuple(self._row_to_checkpoint(r) for r in rows)

    def list_quarantine(self, batch_key: str | None = None) -> tuple[dict[str, object], ...]:
        with self._lock:
            if batch_key is None:
                rows = self._conn.execute("SELECT * FROM spatter_quarantine ORDER BY id ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM spatter_quarantine WHERE batch_key = ? ORDER BY id ASC", (batch_key,)
                ).fetchall()
            return tuple(dict(r) for r in rows)

    def commit_batch_checkpoint(
        self,
        batch_key: str,
        spec_version: int,
        expected_revision: int,
        step_index: int,
        payload_digest: str,
        active_frames: int,
        mean_loss: float,
        weights_before: Sequence[float],
        weights_after: Sequence[float],
        shard_totals: ChamberShardTotals,
        quarantined: Sequence[QuarantineRecord] = (),
    ) -> CommitOutcome:
        """Atomically persist a seam batch checkpoint with idempotency and optimistic locking."""
        with self._lock:
            self._begin_immediate()
            try:
                existing = self._conn.execute(
                    "SELECT * FROM seam_checkpoints WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                active_spec = self._active_spec_unlocked()
                if existing is not None:
                    ckpt = self._row_to_checkpoint(existing)
                    if ckpt.payload_digest != payload_digest:
                        raise IdempotencyConflictError(f"batch_key {batch_key} digest conflict")
                    self._conn.execute("COMMIT")
                    return CommitOutcome(ckpt, True, active_spec.spec_version, active_spec.revision)

                if active_spec.spec_version != spec_version:
                    raise ConcurrencyConflictError(f"spec_version mismatch: v{spec_version} != v{active_spec.spec_version}")
                if active_spec.revision != expected_revision:
                    raise ConcurrencyConflictError(f"revision mismatch: {expected_revision} != {active_spec.revision}")

                next_rev = active_spec.revision + 1
                now = _utc_now()
                self._conn.execute(
                    "INSERT INTO seam_checkpoints (batch_key, spec_version, revision, step_index, status, "
                    "payload_digest, active_frames, mean_loss, weights_before_json, weights_after_json, "
                    "shard_totals_json, retract_reason, created_at) "
                    "VALUES (?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?, '', ?)",
                    (
                        batch_key, spec_version, next_rev, step_index, payload_digest, active_frames,
                        mean_loss, json.dumps(list(weights_before)), json.dumps(list(weights_after)),
                        json.dumps(shard_totals.to_dict()), now,
                    ),
                )
                for q in quarantined:
                    self._conn.execute(
                        "INSERT INTO spatter_quarantine (batch_key, frame_id, chamber_id, spec_version, "
                        "vapor_plume_index, depth_delta_mm, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (batch_key, q.frame_id, q.chamber_id, q.spec_version, q.vapor_plume_index, q.depth_delta_mm, q.reason, now),
                    )
                self._conn.execute(
                    "UPDATE weld_spec_versions SET revision = ?, step_index = ?, weights_json = ? WHERE spec_version = ?",
                    (next_rev, step_index, json.dumps(list(weights_after)), spec_version),
                )
                saved = self._conn.execute("SELECT * FROM seam_checkpoints WHERE batch_key = ?", (batch_key,)).fetchone()
                self._conn.execute("COMMIT")
                return CommitOutcome(self._row_to_checkpoint(saved), False, spec_version, next_rev)
            except Exception:
                self._safe_rollback()
                raise

    def promote_spec_version(self, expected_active_version: int, note: str = "spec_promotion") -> WeldSpecRecord:
        """Create and activate the next monotonic spec_version under BEGIN IMMEDIATE."""
        with self._lock:
            self._begin_immediate()
            try:
                active = self._active_spec_unlocked()
                if active.spec_version != expected_active_version:
                    raise ConcurrencyConflictError(f"expected active v{expected_active_version}, got v{active.spec_version}")
                next_spec = int(self._conn.execute("SELECT MAX(spec_version) AS m FROM weld_spec_versions").fetchone()["m"]) + 1
                self._conn.execute("UPDATE weld_spec_versions SET status = 'SUPERSEDED' WHERE spec_version = ?", (active.spec_version,))
                self._conn.execute(
                    "INSERT INTO weld_spec_versions (spec_version, revision, status, step_index, weights_json, note, created_at) "
                    "VALUES (?, 0, 'ACTIVE', ?, ?, ?, ?)",
                    (next_spec, active.step_index, json.dumps(list(active.weights)), note, _utc_now()),
                )
                row = self._conn.execute("SELECT * FROM weld_spec_versions WHERE spec_version = ?", (next_spec,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_spec(row)
            except Exception:
                self._safe_rollback()
                raise

    def retract_batch(self, batch_key: str, reason: str = "late_pass_retraction") -> RetractionOutcome:
        """Retract a committed batch and return its exact integer shard delta for undo."""
        with self._lock:
            self._begin_immediate()
            try:
                ckpt_row = self._conn.execute("SELECT * FROM seam_checkpoints WHERE batch_key = ?", (batch_key,)).fetchone()
                if ckpt_row is None:
                    raise KeyError(f"unknown batch_key: {batch_key}")
                ckpt = self._row_to_checkpoint(ckpt_row)
                active = self._active_spec_unlocked()
                if ckpt.status == "RETRACTED":
                    self._conn.execute("COMMIT")
                    return RetractionOutcome(
                        batch_key, True, ckpt.shard_totals, active.weights, active.step_index, active.spec_version, active.revision
                    )

                self._conn.execute(
                    "UPDATE seam_checkpoints SET status = 'RETRACTED', retract_reason = ? WHERE batch_key = ?",
                    (reason, batch_key),
                )
                restored_step = max(0, ckpt.step_index - 1)
                next_rev = active.revision + 1
                self._conn.execute(
                    "UPDATE weld_spec_versions SET revision = ?, step_index = ?, weights_json = ? WHERE spec_version = ?",
                    (next_rev, restored_step, json.dumps(list(ckpt.weights_before)), active.spec_version),
                )
                self._conn.execute("COMMIT")
                return RetractionOutcome(
                    batch_key, False, ckpt.shard_totals, ckpt.weights_before, restored_step, active.spec_version, next_rev
                )
            except Exception:
                self._safe_rollback()
                raise

    def rollback_to_spec(self, target_spec_version: int, reason: str = "weld_spec_rollback") -> RollbackDirective:
        """Roll back to a prior spec version and emit a fencing directive for downstream modules."""
        with self._lock:
            self._begin_immediate()
            try:
                active = self._active_spec_unlocked()
                target_row = self._conn.execute(
                    "SELECT * FROM weld_spec_versions WHERE spec_version = ?", (target_spec_version,)
                ).fetchone()
                if target_row is None:
                    raise KeyError(f"target spec_version not found: {target_spec_version}")
                target = self._row_to_spec(target_row)

                inv_rows = self._conn.execute(
                    "SELECT batch_key FROM seam_checkpoints WHERE spec_version > ? AND status = 'COMMITTED' ORDER BY batch_key ASC",
                    (target_spec_version,),
                ).fetchall()
                inv_keys = tuple(str(r["batch_key"]) for r in inv_rows)

                self._conn.execute(
                    "UPDATE seam_checkpoints SET status = 'ROLLED_BACK', retract_reason = ? WHERE spec_version > ? AND status = 'COMMITTED'",
                    (reason, target_spec_version),
                )
                self._conn.execute("UPDATE weld_spec_versions SET status = 'ROLLED_BACK' WHERE spec_version > ?", (target_spec_version,))
                new_v = int(self._conn.execute("SELECT MAX(spec_version) AS m FROM weld_spec_versions").fetchone()["m"]) + 1
                self._conn.execute("UPDATE weld_spec_versions SET status = 'SUPERSEDED' WHERE spec_version = ?", (target_spec_version,))
                self._conn.execute(
                    "INSERT INTO weld_spec_versions (spec_version, revision, status, step_index, weights_json, note, created_at) "
                    "VALUES (?, 0, 'ACTIVE', ?, ?, ?, ?)",
                    (new_v, target.step_index, json.dumps(list(target.weights)), f"rollback_v{active.spec_version}_to_v{target_spec_version}:{reason}", _utc_now()),
                )
                self._conn.execute("COMMIT")
                return RollbackDirective(
                    active.spec_version, target_spec_version, new_v, 0, target.weights, target.step_index, None, inv_keys, reason
                )
            except Exception:
                self._safe_rollback()
                raise
