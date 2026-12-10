"""End-to-end titanium weld alignment pipeline coordinating all domain modules."""

from __future__ import annotations

import threading
from typing import Any, Mapping, Sequence

from ebw_titanium_weld.beam_param_step.contracts import BeamOptimizerConfig, DEFAULT_PARAM_DIM
from ebw_titanium_weld.beam_param_step.service import BeamParamStepService
from ebw_titanium_weld.chamber_reducer.contracts import ChamberShardTotals
from ebw_titanium_weld.chamber_reducer.service import ChamberDyadicReducer, merge_shard_totals
from ebw_titanium_weld.penetration_norm.contracts import PenetrationNormConfig
from ebw_titanium_weld.penetration_norm.service import PenetrationNormService
from ebw_titanium_weld.seam_pulse_intake.contracts import IntakePolicy, SeamPulseFrame
from ebw_titanium_weld.seam_pulse_intake.service import SeamPulseIntakeService
from ebw_titanium_weld.spatter_drift_gate.service import SpatterDriftGateService
from ebw_titanium_weld.weld_state_journal.service import WeldStateJournalService


class WeldAlignmentPipeline:
    """Thread-safe coordinator for intake, normalization, reduction, optimization, and journal.

    In addition to the one-shot :meth:`commit_batch` entry point, the pipeline exposes a
    durable calibration-group protocol (``submit_calibration_part`` +
    ``finalize_calibration_group``) so micro-batches may arrive out of order, be retried
    concurrently, or be back-filled after a process restart while producing exactly the same
    ledger calibration as a single whole-batch commit.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        optimizer_config: BeamOptimizerConfig | None = None,
        norm_config: PenetrationNormConfig | None = None,
        gate_config=None,
        chamber_calibration_enabled: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._opt_config = optimizer_config or BeamOptimizerConfig()
        self._norm_config = norm_config or PenetrationNormConfig()
        self._chamber_calibration_enabled = bool(chamber_calibration_enabled)
        self._intake = SeamPulseIntakeService()
        self._norm = PenetrationNormService(self._norm_config)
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

    # ------------------------------------------------------------------
    # Core calibration accounting shared by whole-batch and group finalize
    # ------------------------------------------------------------------
    def _execute_commit_locked(
        self,
        batch_key: str,
        raw_frames: Sequence[SeamPulseFrame | dict[str, Any]],
        cutoff_ts_ms: int | None,
        micro_batch_size: int | None,
        expected_revision: int | None,
        group_key: str | None = None,
    ) -> dict[str, Any]:
        """Run the full intake->gate->calibration->reduction->step->journal chain.

        The caller must hold ``self._lock``.  Normalization statistics and chamber
        calibrations are estimated exclusively from gate-accepted frames, so quarantined
        spatter can never shift the healthy-weld penetration weights.
        """
        active = self._journal.get_active_spec()
        intake_res = self._intake.ingest(raw_frames, policy=IntakePolicy(cutoff_ts_ms=cutoff_ts_ms))
        combined = intake_res.active_frames + intake_res.masked_frames
        gate_dec = self._gate.evaluate_frames(combined, expected_spec_version=active.spec_version)
        gate_weights = gate_dec.frame_weights

        accepted_frames = [f for f in combined if gate_weights.get(f.frame_id, 0.0) > 0.0]

        mb_size = len(combined) if (not micro_batch_size or micro_batch_size <= 0 or not combined) else micro_batch_size
        partitions = self._intake.partition_micro_batches(combined, mb_size) if combined else [()]

        def _clean_part_stats(part: Sequence[SeamPulseFrame]):
            clean = [f for f in part if gate_weights.get(f.frame_id, 0.0) > 0.0]
            return self._norm.fit_stats(clean)

        merged_stats = self._norm.merge_stats([_clean_part_stats(p) for p in partitions]) if partitions else self._norm.fit_stats(())
        calibrations = (
            self._norm.build_chamber_calibrations(accepted_frames)
            if self._chamber_calibration_enabled and accepted_frames
            else {}
        )

        trial = BeamParamStepService(self._opt_config, self._step.weights, active.spec_version)
        trial.rollback_to_state(active.spec_version, self._step.weights, self._step.step_index)
        shards: list[ChamberShardTotals] = []
        for idx, part in enumerate(partitions):
            if calibrations:
                normed = self._norm.transform_frames_chamber(part, calibrations)
            else:
                normed = self._norm.transform_frames(part, merged_stats)
            shards.append(trial.stage_micro_batch(normed, f"{batch_key}-mb-{idx:03d}", gate_weights))

        merged_shard = merge_shard_totals(shards, shard_id=batch_key)
        w_before = self._step.weights
        step_res = trial.commit_accumulated_step()
        rev_check = active.revision if expected_revision is None else expected_revision

        outcome = self._journal.commit_batch_checkpoint(
            batch_key, active.spec_version, rev_check, step_res.step_index,
            intake_res.active_digest, step_res.active_frames, step_res.mean_loss,
            w_before, step_res.updated_weights, merged_shard, gate_dec.quarantined,
            chamber_calibrations=tuple(calibrations.values()), group_key=group_key,
        )
        self._reducer.apply_shard(batch_key, merged_shard)
        self._step.rollback_to_state(active.spec_version, step_res.updated_weights, step_res.step_index)

        was_duplicate = bool(outcome.was_duplicate)
        return {
            "status": "duplicate_replayed" if was_duplicate else "committed",
            "was_duplicate": was_duplicate,
            "batch_key": batch_key,
            "active_spec_version": outcome.active_spec_version,
            "active_revision": outcome.active_revision,
            "calibration_mode": "chamber_shrunk_baseline" if calibrations else "global_moment",
            "intake": {
                "active_count": intake_res.active_count,
                "masked_count": intake_res.masked_count,
                "rejected_count": intake_res.rejected_count,
                "duplicate_count": intake_res.duplicate_count,
                "active_digest": intake_res.active_digest,
            },
            "gate": gate_dec.to_dict(),
            "chamber_calibrations": {cid: cal.to_dict() for cid, cal in calibrations.items()},
            "step": step_res.to_dict(),
            "checkpoint": outcome.checkpoint.to_dict(),
        }

    def commit_batch(
        self,
        batch_key: str,
        raw_frames: Sequence[SeamPulseFrame | dict[str, Any]],
        cutoff_ts_ms: int | None = None,
        micro_batch_size: int | None = None,
        expected_revision: int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Ingest, gate, normalize, accumulate, step, and durably commit one seam batch.

        The optional ``group_key``/``part_key`` (or ``micro_batch_key``) vocabulary routes
        the call into the durable calibration-group protocol; unknown keyword options are
        accepted for forward compatibility and ignored.
        """
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be a non-empty string")

        group_key = options.pop("group_key", None) or options.pop("calibration_group", None) or options.pop("batch_group", None)
        part_key = options.pop("part_key", None) or options.pop("micro_batch_key", None) or options.pop("shard_key", None)
        finalize_flag = options.pop(
            "finalize_group", options.pop("finalize", options.pop("complete", False))
        )
        if part_key:
            return self.submit_calibration_part(
                group_key=str(group_key or batch_key).strip(),
                part_key=str(part_key).strip(),
                raw_frames=raw_frames,
                cutoff_ts_ms=cutoff_ts_ms,
            )
        if group_key and bool(finalize_flag):
            return self.finalize_calibration_group(
                str(group_key).strip(),
                batch_key=batch_key,
                micro_batch_size=micro_batch_size,
                cutoff_ts_ms=cutoff_ts_ms,
                expected_revision=expected_revision,
            )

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

            return self._execute_commit_locked(
                batch_key=batch_key,
                raw_frames=raw_frames,
                cutoff_ts_ms=cutoff_ts_ms,
                micro_batch_size=micro_batch_size,
                expected_revision=expected_revision,
            )

    # ------------------------------------------------------------------
    # Durable out-of-order micro-batch calibration groups
    # ------------------------------------------------------------------
    def submit_calibration_part(
        self,
        group_key: str,
        part_key: str,
        raw_frames: Sequence[SeamPulseFrame | dict[str, Any]],
        cutoff_ts_ms: int | None = None,
    ) -> dict[str, Any]:
        """Persist one micro-batch part of a calibration group without stepping the model.

        Parts may be submitted in any order and retried safely: identical
        ``(group_key, part_key)`` payloads are idempotent replays, while a different
        payload for the same part key raises :class:`IdempotencyConflictError`.
        """
        if not group_key or not group_key.strip():
            raise ValueError("group_key must be a non-empty string")
        if not part_key or not part_key.strip():
            raise ValueError("part_key must be a non-empty string")

        with self._lock:
            active = self._journal.get_active_spec()
            parsed = self._intake.parse_raw_frames(raw_frames)
            payload = [frame.to_dict() for frame in parsed]
            digest_material = json_dumps_canonical(payload)
            payload_digest = _sha256_hex(digest_material)
            chamber_ids = tuple(sorted({frame.chamber_id for frame in parsed}))
            active_count = sum(1 for frame in parsed if frame.is_active_seam())
            receipt = self._journal.upsert_calibration_part(
                group_key=group_key,
                part_key=part_key,
                spec_version=active.spec_version,
                frames_payload=payload,
                chamber_ids=chamber_ids,
                frame_count=len(parsed),
                active_count=active_count,
                payload_digest=payload_digest,
            )
            return {
                "status": "part_received" if receipt.inserted else "part_replayed",
                **receipt.to_dict(),
                "cutoff_ts_ms": cutoff_ts_ms,
            }

    # Backward/descriptive aliases for the same durable part ingestion.
    submit_micro_batch_part = submit_calibration_part
    add_calibration_part = submit_calibration_part
    stage_calibration_part = submit_calibration_part

    def finalize_calibration_group(
        self,
        group_key: str,
        *,
        batch_key: str | None = None,
        micro_batch_size: int | None = None,
        cutoff_ts_ms: int | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Merge all durable parts of a group and apply exactly one calibration step.

        The accounting is the same single whole-batch computation regardless of part
        arrival order, partition boundaries, or process restarts.  Finalizing an already
        finalized group replays its checkpoint and never applies the ledger twice.
        """
        if not group_key or not group_key.strip():
            raise ValueError("group_key must be a non-empty string")

        with self._lock:
            group = self._journal.get_calibration_group(group_key)
            if group is None:
                raise KeyError(f"unknown calibration group: {group_key}")
            ledger_key = batch_key or group.batch_key or group_key

            if group.status == "FINALIZED":
                ckpt = self._find_checkpoint(ledger_key) or self._find_checkpoint(group.batch_key)
                if ckpt is None:  # pragma: no cover - defensive, group row implies checkpoint
                    raise RuntimeError(f"finalized group {group_key} has no checkpoint")
                return {
                    "status": "duplicate_replayed",
                    "was_duplicate": True,
                    "batch_key": ckpt.batch_key,
                    "group_key": group_key,
                    "active_spec_version": ckpt.spec_version,
                    "active_revision": self._journal.get_active_spec().revision,
                    "calibration_group": group.to_dict(include_parts=True),
                    "checkpoint": ckpt.to_dict(),
                }

            parts = self._journal.list_calibration_parts(group_key)
            if not parts:
                raise ValueError(f"calibration group {group_key} has no micro-batch parts")

            frames: list[SeamPulseFrame] = []
            for part in parts:  # persisted order is part_key order; intake canonicalizes anyway
                for raw in part.frames:
                    frames.append(SeamPulseFrame.from_dict(dict(raw)))

            result = self._execute_commit_locked(
                batch_key=ledger_key,
                raw_frames=frames,
                cutoff_ts_ms=cutoff_ts_ms,
                micro_batch_size=micro_batch_size,
                expected_revision=expected_revision,
                group_key=group_key,
            )
            result["group_key"] = group_key
            result["calibration_group"] = self._journal.get_calibration_group(group_key).to_dict(include_parts=True)
            return result

    complete_calibration_group = finalize_calibration_group
    commit_calibration_group = finalize_calibration_group
    finalize_micro_batches = finalize_calibration_group

    def get_calibration_group(self, group_key: str, include_frames: bool = False) -> dict[str, Any]:
        """Return durable group status and its micro-batch parts."""
        with self._lock:
            group = self._journal.get_calibration_group(group_key, include_frames=include_frames)
            if group is None:
                raise KeyError(f"unknown calibration group: {group_key}")
            return group.to_dict(include_parts=True, include_frames=include_frames)

    def list_calibration_groups(self) -> list[dict[str, Any]]:
        with self._lock:
            return [g.to_dict(include_parts=False) for g in self._journal.list_calibration_groups()]

    def get_chamber_calibrations(self, batch_key: str | None = None) -> dict[str, dict[str, Any]]:
        """Return persisted per-chamber calibration snapshots (latest batch by default)."""
        with self._lock:
            return {cid: cal.to_dict() for cid, cal in self._journal.list_chamber_calibrations(batch_key).items()}

    def commit_chamber_split(
        self,
        group_key: str,
        raw_frames: Sequence[SeamPulseFrame | dict[str, Any]],
        *,
        cutoff_ts_ms: int | None = None,
        micro_batch_size: int | None = None,
        expected_revision: int | None = None,
        batch_key: str | None = None,
    ) -> dict[str, Any]:
        """Submit one durable part per chamber and finalize one equivalent calibration.

        Because finalization replays the canonical whole-frame computation, the ledger
        produced by this split-by-chamber path is identical to a single mixed-chamber
        :meth:`commit_batch` over the same frames.
        """
        with self._lock:
            parsed = self._intake.parse_raw_frames(raw_frames)
            by_chamber: dict[str, list[SeamPulseFrame]] = {}
            for frame in parsed:
                by_chamber.setdefault(frame.chamber_id, []).append(frame)
            for chamber_id in sorted(by_chamber):
                self.submit_calibration_part(
                    group_key=group_key,
                    part_key=f"{group_key}-chamber-{chamber_id}",
                    raw_frames=by_chamber[chamber_id],
                    cutoff_ts_ms=cutoff_ts_ms,
                )
            return self.finalize_calibration_group(
                group_key,
                batch_key=batch_key or group_key,
                micro_batch_size=micro_batch_size,
                cutoff_ts_ms=cutoff_ts_ms,
                expected_revision=expected_revision,
            )

    commit_split_by_chamber = commit_chamber_split
    commit_multi_chamber_split = commit_chamber_split

    def commit_partitioned_group(
        self,
        group_key: str,
        micro_batches: Sequence[Sequence[SeamPulseFrame | dict[str, Any]]],
        *,
        batch_key: str | None = None,
        micro_batch_size: int | None = None,
        cutoff_ts_ms: int | None = None,
        expected_revision: int | None = None,
        part_key_prefix: str = "mb",
    ) -> dict[str, Any]:
        """Persist an ordered sequence of micro-batch parts then finalize one calibration.

        The part order is irrelevant to the ledger (parts are canonicalized and reduced in
        exact integer order); this convenience simply stages every partition under stable
        ``{group_key}-{prefix}-{index:03d}`` part keys and finalizes the group.
        """
        if not group_key or not group_key.strip():
            raise ValueError("group_key must be a non-empty string")
        with self._lock:
            for idx, part in enumerate(micro_batches):
                self.submit_calibration_part(
                    group_key=group_key,
                    part_key=f"{group_key}-{part_key_prefix}-{idx:03d}",
                    raw_frames=part,
                    cutoff_ts_ms=cutoff_ts_ms,
                )
            return self.finalize_calibration_group(
                group_key,
                batch_key=batch_key or group_key,
                micro_batch_size=micro_batch_size,
                cutoff_ts_ms=cutoff_ts_ms,
                expected_revision=expected_revision,
            )

    commit_micro_batches = commit_partitioned_group
    commit_grouped_batch = commit_partitioned_group
    submit_and_finalize_group = commit_partitioned_group

    def _find_checkpoint(self, batch_key: str):
        for ckpt in self._journal.list_checkpoints():
            if ckpt.batch_key == batch_key:
                return ckpt
        return None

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
        """Return active weld spec, history, checkpoints, accumulator, and chamber calibrations."""
        with self._lock:
            active = self._journal.get_active_spec()
            specs = self._journal.list_specs()
            ckpts = self._journal.list_checkpoints()
            snap = self._reducer.snapshot()
            latest_calibrations = self._journal.list_chamber_calibrations()
            return {
                "active_spec": active.to_dict(),
                "specs": [s.to_dict() for s in specs],
                "checkpoints_count": len(ckpts),
                "checkpoints": [c.to_dict() for c in ckpts],
                "quarantine_count": len(self._journal.list_quarantine()),
                "optimizer_state": self._step.state().to_dict(),
                "chamber_calibrations": {
                    cid: cal.to_dict() for cid, cal in latest_calibrations.items()
                },
                "calibration_groups": [g.to_dict(include_parts=False) for g in self._journal.list_calibration_groups()],
                "accumulator": {
                    "spec_version": snap.spec_version,
                    "active_count": snap.active_count,
                    "scaled_vector_sum": list(snap.scaled_vector_sum),
                    "scaled_weight_sum": snap.scaled_weight_sum,
                    "state_digest": snap.state_digest,
                },
            }


def json_dumps_canonical(payload: Sequence[Mapping[str, Any]]) -> str:
    """Stable JSON serialization for part payload digests."""
    import json

    return json.dumps(list(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_hex(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
