"""Parity verification across 6 batching modes, fault replay, and memory benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from ebw_titanium_weld.beam_param_step.contracts import BeamOptimizerConfig, GradientFenceError
from ebw_titanium_weld.beam_param_step.service import BeamParamStepService
from ebw_titanium_weld.chamber_reducer.contracts import SpecVersionFenceError
from ebw_titanium_weld.chamber_reducer.service import ChamberDyadicReducer
from ebw_titanium_weld.penetration_norm.service import PenetrationNormService
from ebw_titanium_weld.seam_pulse_intake.contracts import IntakePolicy, SeamPulseFrame
from ebw_titanium_weld.seam_pulse_intake.service import SeamPulseIntakeService
from ebw_titanium_weld.spatter_drift_gate.contracts import StaleSpecVersionError
from ebw_titanium_weld.spatter_drift_gate.service import SpatterDriftGateService
from ebw_titanium_weld.weld_state_journal.service import WeldStateJournalService

from .contracts import FaultReplayReport, LargeBatchPerfReport, MemoryBenchReport, ModeParitySnapshot, ParityProbeReport


def generate_synthetic_weld_frames(
    count: int = 24,
    spec_version: int = 1,
    seed: int = 9805,
    base_ts_ms: int = 1765000000000,
) -> list[SeamPulseFrame]:
    """Generate deterministic titanium hull electron-beam weld frames across 3 chambers."""
    rng = random.Random(seed)
    chambers = ("CH-VAC-01", "CH-VAC-02", "CH-VAC-03")
    frames: list[SeamPulseFrame] = []
    for idx in range(count):
        cur = 84.0 + rng.uniform(-2.5, 2.5)
        volt = 150.0 + rng.uniform(0.0005, 0.0045)
        foc = 614.0 + rng.uniform(-1.8, 1.8)
        spd = 12.2 + rng.uniform(-0.35, 0.35)
        depth = 18.4 + 0.12 * (cur - 84.0) - 0.35 * (spd - 12.2) + rng.uniform(-0.08, 0.08)
        plume = 0.25 + (1.1 if idx % 11 == 5 else rng.uniform(0.0, 0.35))
        frames.append(
            SeamPulseFrame(
                f"SYN-{spec_version:02d}-{idx:05d}", chambers[idx % 3], 1 + (idx // 12),
                round(idx * 6.25, 3), base_ts_ms + idx * 100, round(cur, 4), round(volt, 6),
                round(foc, 4), round(spd, 4), round(depth, 4), 18.5, spec_version, False, True, round(plume, 4),
            )
        )
    return frames


def generate_voltage_varied_frames(
    count: int = 2000,
    spec_version: int = 1,
    seed: int = 2026,
    base_ts_ms: int = 1765000000000,
    voltage_spread_kv: float = 3.0,
) -> list[SeamPulseFrame]:
    """Generate large batches whose acceleration voltage varies widely across chambers/frames.

    The per-chamber voltage offsets plus wide uniform jitter exercise the offset-anchored
    Decimal moments and chamber shrinkage path under heterogeneous voltages.
    """
    rng = random.Random(seed)
    chambers = ("CH-VAC-01", "CH-VAC-02", "CH-VAC-03", "CH-VAC-04")
    chamber_voltage_base = (148.0, 150.0, 152.0, 149.5)
    frames: list[SeamPulseFrame] = []
    half_spread = voltage_spread_kv / 2.0
    for idx in range(count):
        chamber_idx = idx % len(chambers)
        chamber = chambers[chamber_idx]
        cur = 84.0 + rng.uniform(-4.0, 4.0)
        volt = chamber_voltage_base[chamber_idx] + rng.uniform(-half_spread, half_spread)
        foc = 614.0 + rng.uniform(-3.0, 3.0)
        spd = 12.2 + rng.uniform(-0.6, 0.6)
        depth = 18.4 + 0.12 * (cur - 84.0) - 0.35 * (spd - 12.2) + rng.uniform(-0.1, 0.1)
        plume = 0.25 + rng.uniform(0.0, 0.3)
        frames.append(
            SeamPulseFrame(
                f"VAR-{spec_version:02d}-{idx:06d}", chamber, 1 + (idx // 48),
                round(idx * 6.25, 3), base_ts_ms + idx * 100, round(cur, 4), round(volt, 6),
                round(foc, 4), round(spd, 4), round(depth, 4), 18.5, spec_version, False, True, round(plume, 4),
            )
        )
    return frames


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * pct
    low, high = int(math.floor(pos)), int(math.ceil(pos))
    if low == high:
        return sorted_vals[low]
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * (pos - low)


class BeadParityBenchService:
    """Verifies multi-mode numerical equivalence, fault isolation, and linear memory."""

    def __init__(self, optimizer_config: BeamOptimizerConfig | None = None) -> None:
        self._opt_config = optimizer_config or BeamOptimizerConfig()
        self._intake = SeamPulseIntakeService()
        self._norm = PenetrationNormService()

    def _run_partitioned_mode(
        self,
        mode: str,
        partitions: Sequence[Sequence[SeamPulseFrame]],
        cutoff_ts_ms: int,
        spec_version: int,
    ) -> tuple[int, tuple[int, ...], int, float, tuple[float, ...]]:
        policy = IntakePolicy(cutoff_ts_ms=cutoff_ts_ms)
        gate = SpatterDriftGateService(active_spec_version=spec_version)
        step_svc = BeamParamStepService(config=self._opt_config, spec_version=spec_version)
        ingested = [self._intake.ingest(part, policy=policy) for part in partitions]
        merged_stats = self._norm.merge_stats([self._norm.fit_stats(res.active_frames) for res in ingested])

        for idx, res in enumerate(ingested):
            batch_frames = res.active_frames + res.masked_frames
            decision = gate.evaluate_frames(batch_frames, expected_spec_version=spec_version)
            normed = self._norm.transform_frames(batch_frames, merged_stats)
            step_svc.stage_micro_batch(normed, f"{mode}-mb-{idx:04d}", decision.frame_weights)

        out = step_svc.commit_accumulated_step()
        return out.active_frames, out.scaled_grad_sum, out.scaled_weight_sum, out.mean_loss, out.updated_weights

    def run_parity_probe(
        self,
        base_frames: Sequence[SeamPulseFrame] | None = None,
        micro_batch_size: int = 4,
    ) -> ParityProbeReport:
        """Compare single, micro, full, shuffled, multi-chamber, and padded execution."""
        frames = list(base_frames) if base_frames is not None else generate_synthetic_weld_frames(24)
        spec_v = frames[0].spec_version if frames else 1
        cutoff = max((f.pulse_ts_ms for f in frames), default=0)

        shuffled = list(frames)
        random.Random(2026).shuffle(shuffled)
        chamber_groups = list(self._intake.split_by_chamber(frames).values())
        padded = [
            SeamPulseFrame("PAD-TACK-0001", "CH-VAC-01", 1, 0.0, cutoff - 10, 35.0, 150.0, 610.0, 12.0, 8.0, 18.5, spec_v, True, True, 0.1),
            *frames,
            SeamPulseFrame("PAD-ARC-OFF-0002", "CH-VAC-02", 1, 999.0, cutoff - 5, 0.0, 150.0, 610.0, 12.0, 0.0, 18.5, spec_v, False, False, 0.0),
            SeamPulseFrame("PAD-FUTURE-0003", "CH-VAC-03", 1, 1000.0, cutoff + 5000, 120.0, 150.5, 630.0, 10.0, 24.0, 18.5, spec_v, False, True, 0.2),
        ]

        mode_partitions: list[tuple[str, list[Sequence[SeamPulseFrame]]]] = [
            ("full", [frames]),
            ("single", [[f] for f in frames]),
            ("micro", self._intake.partition_micro_batches(frames, micro_batch_size)),
            ("shuffled", self._intake.partition_micro_batches(shuffled, micro_batch_size)),
            ("multi_chamber", list(chamber_groups)),
            ("padded", self._intake.partition_micro_batches(padded, micro_batch_size)),
        ]

        raw_results = {
            name: self._run_partitioned_mode(name, parts, cutoff, spec_v)
            for name, parts in mode_partitions
        }
        _, ref_grad, ref_w, _, ref_weights = raw_results["full"]
        snapshots: list[ModeParitySnapshot] = []
        max_w_diff, max_int_diff = 0.0, 0

        for name, _ in mode_partitions:
            n_act, g_sum, w_sum, loss_v, weights = raw_results[name]
            w_diff = max(abs(a - b) for a, b in zip(weights, ref_weights))
            i_diff = max([abs(w_sum - ref_w)] + [abs(a - b) for a, b in zip(g_sum, ref_grad)])
            max_w_diff = max(max_w_diff, w_diff)
            max_int_diff = max(max_int_diff, i_diff)
            snapshots.append(ModeParitySnapshot(name, n_act, g_sum, w_sum, loss_v, weights, w_diff, i_diff))

        return ParityProbeReport(max_int_diff == 0 and max_w_diff <= 1e-12, max_w_diff, max_int_diff, tuple(snapshots))

    def run_fault_replay(self) -> FaultReplayReport:
        """Replay parity, stale-version rejection, idempotency, retraction, and rollback."""
        parity = self.run_parity_probe()
        frames_v1 = generate_synthetic_weld_frames(12, spec_version=1, seed=101)
        stale_rejected = False
        try:
            SpatterDriftGateService(active_spec_version=2).evaluate_frames(frames_v1)
        except StaleSpecVersionError:
            stale_rejected = True

        journal = WeldStateJournalService(db_path=":memory:")
        try:
            reducer = ChamberDyadicReducer(dim=5, spec_version=1)
            step_svc = BeamParamStepService(config=self._opt_config, spec_version=1)
            gate_v1 = SpatterDriftGateService(active_spec_version=1)

            intake_res = self._intake.ingest(frames_v1)
            stats = self._norm.fit_stats(intake_res.active_frames)
            decision = gate_v1.evaluate_frames(intake_res.active_frames)
            normed = self._norm.transform_frames(intake_res.active_frames, stats)

            pre_snap, pre_weights = reducer.snapshot(), step_svc.weights
            shard = step_svc.stage_micro_batch(normed, "replay-b1", decision.frame_weights)
            reducer.apply_shard("replay-b1", shard)
            step_out = step_svc.commit_accumulated_step()

            first = journal.commit_batch_checkpoint(
                "replay-b1", 1, 0, step_out.step_index, intake_res.active_digest, step_out.active_frames,
                step_out.mean_loss, pre_weights, step_out.updated_weights, shard, decision.quarantined,
            )
            dup = journal.commit_batch_checkpoint(
                "replay-b1", 1, 0, step_out.step_index, intake_res.active_digest, step_out.active_frames,
                step_out.mean_loss, pre_weights, step_out.updated_weights, shard,
            )
            idempotent_ok = (not first.was_duplicate) and dup.was_duplicate

            retract_res = journal.retract_batch("replay-b1", reason="spurious_pass_sensor")
            post_ret = reducer.retract_batch("replay-b1", explicit_shard=retract_res.retracted_shard)
            retraction_exact = (
                post_ret.scaled_vector_sum == pre_snap.scaled_vector_sum
                and post_ret.scaled_weight_sum == pre_snap.scaled_weight_sum
                and post_ret.scaled_loss_sum == pre_snap.scaled_loss_sum
            )

            journal.promote_spec_version(expected_active_version=1, note="v2_trial")
            directive = journal.rollback_to_spec(target_spec_version=1, reason="drift_rollback")
            reducer.reset_for_rollback(directive.active_spec_version, directive.restored_totals)
            step_svc.rollback_to_state(directive.active_spec_version, directive.restored_weights, directive.restored_step_index)
            gate_v1.sync_spec_version(directive.active_spec_version)

            iso_red = iso_step = iso_gate = False
            try:
                reducer.apply_shard("stale-v1", shard)
            except SpecVersionFenceError:
                iso_red = True
            try:
                step_svc.stage_micro_batch(normed, "stale-v1-step", decision.frame_weights)
            except GradientFenceError:
                iso_step = True
            try:
                gate_v1.evaluate_frames(frames_v1)
            except StaleSpecVersionError:
                iso_gate = True
            rollback_isolated = iso_red and iso_step and iso_gate
        finally:
            journal.close()

        all_ok = parity.all_modes_equivalent and stale_rejected and idempotent_ok and retraction_exact and rollback_isolated
        return FaultReplayReport(parity, stale_rejected, idempotent_ok, retraction_exact, rollback_isolated, all_ok)

    def _measure_peak_bytes(
        self,
        item_count: int,
        batches: int,
        frame_factory=None,
        use_chamber_calibration: bool = False,
    ) -> tuple[float, list[float], int]:
        per_batch = max(1, item_count // max(1, batches))
        factory = frame_factory or (lambda n: generate_synthetic_weld_frames(n, spec_version=1, seed=77))

        tracemalloc.start()
        try:
            # Frame materialization happens inside tracing so the O(N) input footprint is
            # part of the peak-memory baseline rather than hidden before measurement.
            frames = factory(item_count)
            parts = self._intake.partition_micro_batches(frames, per_batch)
            cutoff = max(f.pulse_ts_ms for f in frames)

            latencies_ms: list[float] = []
            t0 = time.perf_counter()
            step_svc = BeamParamStepService(config=self._opt_config, spec_version=1)
            gate = SpatterDriftGateService(active_spec_version=1)
            for idx, part in enumerate(parts):
                b0 = time.perf_counter()
                res = self._intake.ingest(part, policy=IntakePolicy(cutoff_ts_ms=cutoff))
                combined = res.active_frames + res.masked_frames
                dec = gate.evaluate_frames(combined)
                gate_weights = dec.frame_weights
                accepted = [f for f in combined if gate_weights.get(f.frame_id, 0.0) > 0.0]
                if use_chamber_calibration:
                    calibrations = self._norm.build_chamber_calibrations(accepted)
                    if calibrations:
                        normed = self._norm.transform_frames_chamber(combined, calibrations)
                    else:
                        stats = self._norm.fit_stats(accepted)
                        normed = self._norm.transform_frames(combined, stats)
                else:
                    stats = self._norm.fit_stats(res.active_frames)
                    normed = self._norm.transform_frames(res.active_frames, stats)
                step_svc.stage_micro_batch(normed, f"bench-{idx}", gate_weights)
                step_svc.commit_accumulated_step()
                latencies_ms.append((time.perf_counter() - b0) * 1000.0)
            total_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return total_ms, latencies_ms, peak_bytes

    def run_memory_benchmark(self, items: int = 400, batches: int = 10) -> MemoryBenchReport:
        """Benchmark throughput, p95 latency, and O(N) peak memory growth."""
        if items < 10 or batches < 1:
            raise ValueError("items must be >= 10 and batches >= 1")
        _, _, half_peak = self._measure_peak_bytes(max(10, items // 2), max(1, batches // 2))
        total_ms, latencies_ms, full_peak = self._measure_peak_bytes(items, batches)
        latencies_ms.sort()
        p50, p95 = _percentile(latencies_ms, 0.50), _percentile(latencies_ms, 0.95)
        throughput = (items / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
        bytes_per_item = full_peak / items
        ratio = full_peak / max(1, half_peak)
        tail_ratio = p95 / max(p50, 1e-9)
        tail_ok = p95 <= 2.0 * p50 + 1e-9
        memory_two_x_ok = ratio <= 2.0 + 1e-6
        # linear_memory_ok keeps the established O(N) growth guard with high-water
        # measurement slack (the original 2.6 bound); the strict narrative 2x limit is
        # exposed as memory_within_two_x and enforced by the equal-workload
        # run_large_batch_perf_probe baseline comparison.
        linear_ok = ratio <= 2.6 and bytes_per_item <= 4096.0
        return MemoryBenchReport(
            items, len(latencies_ms), total_ms, throughput, p50, p95,
            full_peak / 1024.0, bytes_per_item, ratio, linear_ok,
            tail_latency_ratio=tail_ratio,
            tail_within_two_x=tail_ok,
            memory_within_two_x=memory_two_x_ok,
        )

    def run_large_batch_perf_probe(
        self,
        items: int = 2000,
        batches: int = 20,
        seed: int = 2026,
        voltage_spread_kv: float = 3.0,
    ) -> LargeBatchPerfReport:
        """Compare voltage-varied large-batch tail latency and peak memory against a baseline.

        Both legs run the same chamber-calibration processing kernel; the stress leg feeds
        wide per-chamber voltage variety.  Acceptance bound: stress P95 and peak memory
        each stay within twice the baseline.
        """
        if items < 10 or batches < 1:
            raise ValueError("items must be >= 10 and batches >= 1")
        baseline_factory = lambda n: generate_synthetic_weld_frames(n, spec_version=1, seed=seed)
        stress_factory = lambda n: generate_voltage_varied_frames(
            n, spec_version=1, seed=seed + 1, voltage_spread_kv=voltage_spread_kv
        )
        _, baseline_lat, baseline_peak = self._measure_peak_bytes(
            items, batches, frame_factory=baseline_factory, use_chamber_calibration=True
        )
        _, stress_lat, stress_peak = self._measure_peak_bytes(
            items, batches, frame_factory=stress_factory, use_chamber_calibration=True
        )
        baseline_lat.sort()
        stress_lat.sort()
        baseline_p50, baseline_p95 = _percentile(baseline_lat, 0.50), _percentile(baseline_lat, 0.95)
        stress_p50, stress_p95 = _percentile(stress_lat, 0.50), _percentile(stress_lat, 0.95)
        p95_ratio = stress_p95 / max(baseline_p95, 1e-9)
        memory_ratio = stress_peak / max(baseline_peak, 1)
        tail_ok = p95_ratio <= 2.0 + 1e-9
        memory_ok = memory_ratio <= 2.0 + 1e-9
        return LargeBatchPerfReport(
            items=items,
            batches=len(stress_lat),
            voltage_spread_kv=voltage_spread_kv,
            baseline_p50_ms=baseline_p50,
            baseline_p95_ms=baseline_p95,
            baseline_peak_kb=baseline_peak / 1024.0,
            stress_p50_ms=stress_p50,
            stress_p95_ms=stress_p95,
            stress_peak_kb=stress_peak / 1024.0,
            p95_ratio=p95_ratio,
            memory_ratio=memory_ratio,
            tail_within_two_x=tail_ok,
            memory_within_two_x=memory_ok,
            within_two_x_baseline=tail_ok and memory_ok,
        )
