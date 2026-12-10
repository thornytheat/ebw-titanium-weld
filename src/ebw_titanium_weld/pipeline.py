"""End-to-end titanium weld alignment pipeline coordinating all domain modules."""

from __future__ import annotations

import threading
from typing import Any, Sequence

from ebw_titanium_weld.beam_param_step.contracts import BeamOptimizerConfig, DEFAULT_PARAM_DIM
from ebw_titanium_weld.beam_param_step.service import BeamParamStepService
from ebw_titanium_weld.chamber_reducer.contracts import ChamberShardTotals
from ebw_titanium_weld.chamber_reducer.service import ChamberDyadicReducer, merge_shard_totals
from ebw_titanium_weld.penetration_norm.contracts import PenetrationNormConfig
from ebw_titanium_weld.penetration_norm.service import PenetrationNormService
from ebw_titanium_weld.seam_pulse_intake.contracts import IntakePolicy, SeamPulseFrame
from ebw_titanium_weld.seam_pulse_intake.service import SeamPulseIntakeService
from ebw_titanium_weld.spatter_drift_gate.contracts import SpatterGateConfig
from ebw_titanium_weld.spatter_drift_gate.service import SpatterDriftGateService
from ebw_titanium_weld.weld_state_journal.service import WeldStateJournalService


class WeldAlignmentPipeline:
    """Thread-safe coordinator for intake, normalization, reduction, optimization, and journal."""

    def __init__(
        self,
        db_path: str = ":memory:",
        optimizer_config: BeamOptimizerConfig | None = None,
        norm_config: PenetrationNormConfig | None = None,
        gate_config: SpatterGateConfig | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._opt_config = optimizer_config or BeamOptimizerConfig()
        self._intake = SeamPulseIntakeService()
        self._norm = PenetrationNormService(norm_config)
        init_w = (self._opt_config.initial_bias,) + (0.0,) * (DEFAULT_PARAM_DIM - 1)
        self._journal = WeldStateJournalService(db_path=db_path, initial_weights=init_w)
        active = self._journal.get_active_spec()
        self._gate = SpatterDriftGateService(config=gate_config, active_spec_version=active.spec_version)
        self._reducer = ChamberDyadicReducer(dim=DEFAULT_PARAM_DIM, spec_version=active.spec_version)
        self._step = BeamParamStepService(self._opt_config, active.weights, active.spec_version)
        self._restore_in_memory_state()

    def _restore_in_memory_state(self) -> None:
        active = self._journal.get_active_spec()
        self._gate.sync_spec_version(active.spec_version)
        self._reducer.reset_for_rollback(active.spec_version)
        self._step.rollback_to_state(active.spec_version, active.weights, active.step_index)
        for ckpt in self._journal.list_checkpoints(spec_version=active.spec_version):
            if ckpt.status == "COMMITTED":
                self._reducer.apply_shard(ckpt.batch_key, ckpt.shard_totals)

    def close(self) -> None:
        with self._lock:
            self._journal.close()

    @property
    def active_spec_version(self) -> int:
        return self._journal.get_active_spec().spec_version

    def commit_batch(
        self,
        batch_key: str,
        raw_frames: Sequence[SeamPulseFrame | dict[str, Any]],
        cutoff_ts_ms: int | None = None,
        micro_batch_size: int | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Ingest, gate, normalize, accumulate, step, and durably commit one seam batch."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be a non-empty string")

        with self._lock:
            active = self._journal.get_active_spec()
            intake_res = self._intake.ingest(raw_frames, policy=IntakePolicy(cutoff_ts_ms=cutoff_ts_ms))
            existing = {c.batch_key: c for c in self._journal.list_checkpoints()}
            if batch_key in existing:
                prev = existing[batch_key]
                outcome = self._journal.commit_batch_checkpoint(
                    batch_key, active.spec_version, active.revision, active.step_index,
                    intake_res.active_digest, intake_res.active_count, prev.mean_loss,
                    prev.weights_before, prev.weights_after, prev.shard_totals,
                )
                return {
                    "status": "duplicate_replayed",
                    "was_duplicate": outcome.was_duplicate,
                    "batch_key": batch_key,
                    "active_spec_version": outcome.active_spec_version,
                    "active_revision": outcome.active_revision,
                    "checkpoint": outcome.checkpoint.to_dict(),
                }

            combined = intake_res.active_frames + intake_res.masked_frames
            gate_dec = self._gate.evaluate_frames(combined, expected_spec_version=active.spec_version)
            mb_size = len(combined) if (not micro_batch_size or micro_batch_size <= 0 or not combined) else micro_batch_size
            partitions = self._intake.partition_micro_batches(combined, mb_size) if combined else [()]
            merged_stats = self._norm.merge_stats([self._norm.fit_stats(p) for p in partitions])

            trial = BeamParamStepService(self._opt_config, self._step.weights, active.spec_version)
            trial.rollback_to_state(active.spec_version, self._step.weights, self._step.step_index)
            shards: list[ChamberShardTotals] = []
            for idx, part in enumerate(partitions):
                normed = self._norm.transform_frames(part, merged_stats)
                shards.append(trial.stage_micro_batch(normed, f"{batch_key}-mb-{idx:03d}", gate_dec.frame_weights))

            merged_shard = merge_shard_totals(shards, shard_id=batch_key)
            w_before = self._step.weights
            step_res = trial.commit_accumulated_step()
            rev_check = active.revision if expected_revision is None else expected_revision

            outcome = self._journal.commit_batch_checkpoint(
                batch_key, active.spec_version, rev_check, step_res.step_index,
                intake_res.active_digest, step_res.active_frames, step_res.mean_loss,
                w_before, step_res.updated_weights, merged_shard, gate_dec.quarantined,
            )
            self._reducer.apply_shard(batch_key, merged_shard)
            self._step.rollback_to_state(active.spec_version, step_res.updated_weights, step_res.step_index)
            return {
                "status": "committed",
                "was_duplicate": False,
                "batch_key": batch_key,
                "active_spec_version": outcome.active_spec_version,
                "active_revision": outcome.active_revision,
                "intake": {
                    "active_count": intake_res.active_count,
                    "masked_count": intake_res.masked_count,
                    "rejected_count": intake_res.rejected_count,
                    "duplicate_count": intake_res.duplicate_count,
                    "active_digest": intake_res.active_digest,
                },
                "gate": gate_dec.to_dict(),
                "step": step_res.to_dict(),
                "checkpoint": outcome.checkpoint.to_dict(),
            }

    def promote_spec(self, note: str = "spec_promotion") -> dict[str, Any]:
        """Promote to the next weld spec version and synchronize downstream modules."""
        with self._lock:
            cur = self._journal.get_active_spec()
            promoted = self._journal.promote_spec_version(cur.spec_version, note=note)
            self._gate.sync_spec_version(promoted.spec_version)
            self._reducer.reset_for_rollback(promoted.spec_version)
            self._step.rollback_to_state(promoted.spec_version, promoted.weights, promoted.step_index)
            return promoted.to_dict()

    def retract_batch(self, batch_key: str, reason: str = "late_pass_retraction") -> dict[str, Any]:
        """Retract a committed batch with exact 10^12 integer subtraction undo."""
        with self._lock:
            out = self._journal.retract_batch(batch_key=batch_key, reason=reason)
            if not out.already_retracted:
                self._reducer.retract_batch(batch_key, explicit_shard=out.retracted_shard)
                self._step.rollback_to_state(out.active_spec_version, out.restored_weights, out.restored_step_index)
            snap = self._reducer.snapshot()
            return {
                "status": "already_retracted" if out.already_retracted else "retracted",
                "batch_key": out.batch_key,
                "already_retracted": out.already_retracted,
                "active_spec_version": out.active_spec_version,
                "active_revision": out.active_revision,
                "restored_step_index": out.restored_step_index,
                "restored_weights": list(out.restored_weights),
                "accumulator_scaled_sum": list(snap.scaled_vector_sum),
                "accumulator_weight_sum": snap.scaled_weight_sum,
            }

    def rollback_to_spec(self, target_spec_version: int, reason: str = "weld_spec_rollback") -> dict[str, Any]:
        """Atomically roll back spec version and isolate reducer, optimizer, and spatter gate."""
        with self._lock:
            d = self._journal.rollback_to_spec(target_spec_version, reason=reason)
            self._reducer.reset_for_rollback(d.active_spec_version, d.restored_totals)
            self._step.rollback_to_state(d.active_spec_version, d.restored_weights, d.restored_step_index)
            self._gate.sync_spec_version(d.active_spec_version)
            return {
                "status": "rolled_back",
                "directive": d.to_dict(),
                "optimizer_state": self._step.state().to_dict(),
                "gate_spec_version": self._gate.active_spec_version,
                "reducer_spec_version": self._reducer.spec_version,
            }

    def get_specs_overview(self) -> dict[str, Any]:
        """Return active weld spec, history, checkpoints, and accumulator snapshot."""
        with self._lock:
            active = self._journal.get_active_spec()
            specs = self._journal.list_specs()
            ckpts = self._journal.list_checkpoints()
            snap = self._reducer.snapshot()
            return {
                "active_spec": active.to_dict(),
                "specs": [s.to_dict() for s in specs],
                "checkpoints_count": len(ckpts),
                "checkpoints": [c.to_dict() for c in ckpts],
                "quarantine_count": len(self._journal.list_quarantine()),
                "optimizer_state": self._step.state().to_dict(),
                "accumulator": {
                    "spec_version": snap.spec_version,
                    "active_count": snap.active_count,
                    "scaled_vector_sum": list(snap.scaled_vector_sum),
                    "scaled_weight_sum": snap.scaled_weight_sum,
                    "state_digest": snap.state_digest,
                },
            }
