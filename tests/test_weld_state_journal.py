"""Tests for weld_state_journal SQLite WAL, locking, idempotency, retraction, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ebw_titanium_weld.chamber_reducer.contracts import ChamberShardTotals
from ebw_titanium_weld.spatter_drift_gate.contracts import QuarantineRecord
from ebw_titanium_weld.weld_state_journal.contracts import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
)
from ebw_titanium_weld.weld_state_journal.service import WeldStateJournalService


def _shard(shard_id: str, spec_version: int = 1, vec: tuple[int, ...] = (100, 200, 300, 400, 500)) -> ChamberShardTotals:
    return ChamberShardTotals(shard_id, spec_version, 5, 4, vec, 4 * 10**12, 5 * 10**11, f"digest-{shard_id}")


class TestWeldStateJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.journal = WeldStateJournalService(db_path=":memory:")
        self.w0 = (18.0, 0.0, 0.0, 0.0, 0.0)
        self.w1 = (18.2, 0.05, -0.02, 0.01, -0.03)

    def tearDown(self) -> None:
        self.journal.close()

    def test_wal_file_database_persists_specs_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "weld_journal.sqlite3")
            j1 = WeldStateJournalService(db_path=db_file)
            q = QuarantineRecord("F-SPAT", "CH-VAC-02", 1, 4.9, 3.8, "severe_vapor_plume_spatter")
            j1.commit_batch_checkpoint(
                "B-FILE-01", 1, 0, 1, "dig-01", 4, 0.12, self.w0, self.w1, _shard("B-FILE-01"), (q,)
            )
            j1.close()

            j2 = WeldStateJournalService(db_path=db_file)
            try:
                active = j2.get_active_spec()
                self.assertEqual((active.revision, active.step_index), (1, 1))
                self.assertEqual(len(j2.list_checkpoints()), 1)
                self.assertEqual(len(j2.list_quarantine("B-FILE-01")), 1)
            finally:
                j2.close()

    def test_idempotent_batch_key_replay_does_not_double_commit(self) -> None:
        first = self.journal.commit_batch_checkpoint(
            "B-IDEMP-01", 1, 0, 1, "same-digest", 4, 0.2, self.w0, self.w1, _shard("B-IDEMP-01")
        )
        replay = self.journal.commit_batch_checkpoint(
            "B-IDEMP-01", 1, 0, 1, "same-digest", 4, 0.2, self.w0, self.w1, _shard("B-IDEMP-01")
        )
        self.assertFalse(first.was_duplicate)
        self.assertTrue(replay.was_duplicate)
        self.assertEqual(self.journal.get_active_spec().revision, 1)

    def test_idempotent_batch_key_different_digest_raises_conflict(self) -> None:
        self.journal.commit_batch_checkpoint(
            "B-CONFLICT", 1, 0, 1, "digest-a", 4, 0.1, self.w0, self.w1, _shard("B-CONFLICT")
        )
        with self.assertRaises(IdempotencyConflictError):
            self.journal.commit_batch_checkpoint(
                "B-CONFLICT", 1, 1, 2, "digest-b", 4, 0.1, self.w1, self.w0, _shard("B-CONFLICT")
            )

    def test_optimistic_concurrency_rejects_stale_revision(self) -> None:
        self.journal.commit_batch_checkpoint(
            "B-REV-1", 1, 0, 1, "d1", 4, 0.1, self.w0, self.w1, _shard("B-REV-1")
        )
        with self.assertRaises(ConcurrencyConflictError):
            self.journal.commit_batch_checkpoint(
                "B-REV-2", 1, 0, 2, "d2", 4, 0.1, self.w1, self.w0, _shard("B-REV-2")
            )

    def test_late_pass_retraction_returns_exact_shard_and_is_idempotent(self) -> None:
        shard = _shard("B-RET-1", vec=(999, -888, 777, -666, 555))
        self.journal.commit_batch_checkpoint(
            "B-RET-1", 1, 0, 1, "d-ret", 4, 0.3, self.w0, self.w1, shard
        )
        out = self.journal.retract_batch("B-RET-1", reason="late_sensor_drift")
        self.assertFalse(out.already_retracted)
        self.assertEqual(out.retracted_shard.scaled_vector_sum, shard.scaled_vector_sum)
        self.assertEqual(out.restored_weights, self.w0)
        self.assertEqual(self.journal.get_active_spec().weights, self.w0)
        self.assertTrue(self.journal.retract_batch("B-RET-1", reason="repeat").already_retracted)

    def test_promote_and_rollback_marks_superseded_checkpoints_and_advances_fence(self) -> None:
        self.journal.commit_batch_checkpoint(
            "B-V1", 1, 0, 1, "d-v1", 4, 0.1, self.w0, self.w1, _shard("B-V1", spec_version=1)
        )
        v2 = self.journal.promote_spec_version(expected_active_version=1, note="v2_cap_pass")
        self.assertEqual(v2.spec_version, 2)
        self.journal.commit_batch_checkpoint(
            "B-V2", 2, 0, 2, "d-v2", 4, 0.9, self.w1, (19.5, 0.4, 0.1, 0.1, 0.1), _shard("B-V2", spec_version=2)
        )

        directive = self.journal.rollback_to_spec(target_spec_version=1, reason="drift_detected")
        self.assertEqual((directive.from_spec_version, directive.target_spec_version, directive.active_spec_version), (2, 1, 3))
        self.assertEqual(directive.restored_weights, self.w1)
        self.assertEqual(directive.invalidated_batch_keys, ("B-V2",))
        self.assertEqual(self.journal.get_active_spec().spec_version, 3)

    def test_unknown_retract_and_rollback_target_raise_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.journal.retract_batch("NO-SUCH-BATCH")
        with self.assertRaises(KeyError):
            self.journal.rollback_to_spec(target_spec_version=99)


if __name__ == "__main__":
    unittest.main()
