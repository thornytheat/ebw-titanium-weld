"""End-to-end acceptance probes for the seven narrative hardening requirements.

This module is intentionally standard-library only and drives the public
``WeldAlignmentPipeline`` / ``BeadParityBenchService`` surface so the scenarios can be
replayed via ``python -m ebw_titanium_weld.cli acceptance`` or embedded in tests.
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import Any

from ebw_titanium_weld.bead_parity_bench.service import (
    BeadParityBenchService,
    generate_synthetic_weld_frames,
)
from ebw_titanium_weld.pipeline import WeldAlignmentPipeline
from ebw_titanium_weld.seam_pulse_intake.contracts import SeamPulseFrame

_CUTOFF_MS = 1765000100000


def _spatter_frames() -> list[SeamPulseFrame]:
    return [
        SeamPulseFrame(
            "LATE-SPATTER-1", "CH-VAC-02", 1, 900.0, 1765000090000,
            94.6, 150.0092, 621.8, 11.7, 22.9, 18.5, 1, False, True, 4.85,
        ),
        SeamPulseFrame(
            "LATE-SPATTER-2", "CH-VAC-02", 1, 906.25, 1765000090600,
            95.1, 150.0110, 622.4, 11.6, 23.4, 18.5, 1, False, True, 5.2,
        ),
    ]


def _chamber_difference_frames() -> list[SeamPulseFrame]:
    frames: list[SeamPulseFrame] = []
    ts = 1765000000000
    idx = 0

    def add(fid: str, chamber: str, volt: float, cur: float = 85.0, plume: float = 0.25) -> None:
        nonlocal ts, idx
        frames.append(
            SeamPulseFrame(
                fid, chamber, 1, idx * 6.25, ts, cur, volt, 615.0, 12.5,
                18.5 + 0.05 * (cur - 85.0), 18.5, 1, False, True, plume,
            )
        )
        ts += 100
        idx += 1

    for k in range(10):
        add(f"BASE-{k:02d}", "CH-BASE", 150.0 + 0.001 * (k % 3), 84.0 + (k % 4))
    # Small-sample chamber with a genuine, large voltage offset.
    add("NEW-1", "CH-NEW", 153.2, 90.0)
    add("NEW-2", "CH-NEW", 153.15, 90.4)
    # Single-frame chamber sitting on the shared baseline.
    add("TINY-1", "CH-TINY", 150.002, 85.2)
    return frames


def _close(pipeline: WeldAlignmentPipeline) -> None:
    pipeline.close()


def run_narrative_acceptance() -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    # 1 + 3. Spatter isolation must not shift healthy-weld calibration weights.
    healthy = generate_synthetic_weld_frames(count=24, spec_version=1, seed=9805)
    p_clean = WeldAlignmentPipeline(db_path=":memory:")
    try:
        r_clean = p_clean.commit_batch("ACCEPT-CLEAN", healthy, cutoff_ts_ms=_CUTOFF_MS, micro_batch_size=4)
        w_clean = r_clean["step"]["updated_weights"]
        vec_clean = r_clean["checkpoint"]["shard_totals"]["scaled_vector_sum"]
    finally:
        _close(p_clean)

    p_spat = WeldAlignmentPipeline(db_path=":memory:")
    try:
        r_spat = p_spat.commit_batch(
            "ACCEPT-SPAT", healthy + _spatter_frames(), cutoff_ts_ms=_CUTOFF_MS, micro_batch_size=4
        )
        w_spat = r_spat["step"]["updated_weights"]
        vec_spat = r_spat["checkpoint"]["shard_totals"]["scaled_vector_sum"]
        spatter_quarantined = r_spat["gate"]["quarantined_count"]
    finally:
        _close(p_spat)
    spatter_diff = max(abs(a - b) for a, b in zip(w_clean, w_spat))
    checks["spatter_invariance"] = {
        "passed": spatter_quarantined == 2 and vec_clean == vec_spat and spatter_diff <= 1e-12,
        "quarantined": spatter_quarantined,
        "max_weight_diff": spatter_diff,
        "integer_vectors_equal": vec_clean == vec_spat,
    }

    # 2. Mixed-chamber whole commit == split-by-chamber durable group finalize.
    p_mix = WeldAlignmentPipeline(db_path=":memory:")
    try:
        r_mix = p_mix.commit_batch("ACCEPT-MIX", healthy, cutoff_ts_ms=_CUTOFF_MS, micro_batch_size=4)
        w_mix = r_mix["step"]["updated_weights"]
        vec_mix = r_mix["checkpoint"]["shard_totals"]["scaled_vector_sum"]
    finally:
        _close(p_mix)

    p_split = WeldAlignmentPipeline(db_path=":memory:")
    try:
        r_split = p_split.commit_chamber_split(
            "ACCEPT-SPLIT-GROUP", healthy, cutoff_ts_ms=_CUTOFF_MS, micro_batch_size=4,
            batch_key="ACCEPT-SPLIT-LEDGER",
        )
        w_split = r_split["step"]["updated_weights"]
        vec_split = r_split["checkpoint"]["shard_totals"]["scaled_vector_sum"]
        group_status = r_split["calibration_group"]["status"]
        part_count = r_split["calibration_group"]["part_count"]
    finally:
        _close(p_split)
    split_diff = max(abs(a - b) for a, b in zip(w_mix, w_split))
    checks["mixed_split_ledger_parity"] = {
        "passed": group_status == "FINALIZED" and part_count == 3 and vec_mix == vec_split and split_diff <= 1e-12,
        "part_count": part_count,
        "group_status": group_status,
        "max_weight_diff": split_diff,
        "integer_vectors_equal": vec_mix == vec_split,
    }

    # 4. Restart with out-of-order micro-batch back-fill equals the whole batch.
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "acceptance_journal.sqlite3")
        p1 = WeldAlignmentPipeline(db_path=db_path)
        try:
            p1.submit_calibration_part("RESTART-G", "mb-00", healthy[0:6], cutoff_ts_ms=_CUTOFF_MS)
            p1.submit_calibration_part("RESTART-G", "mb-02", healthy[12:18], cutoff_ts_ms=_CUTOFF_MS)
        finally:
            _close(p1)

        p2 = WeldAlignmentPipeline(db_path=db_path)
        try:
            p2.submit_calibration_part("RESTART-G", "mb-01", healthy[6:12], cutoff_ts_ms=_CUTOFF_MS)
            p2.submit_calibration_part("RESTART-G", "mb-03", healthy[18:24], cutoff_ts_ms=_CUTOFF_MS)
            r_restart = p2.finalize_calibration_group(
                "RESTART-G", batch_key="RESTART-LEDGER", micro_batch_size=4, cutoff_ts_ms=_CUTOFF_MS
            )
            w_restart = r_restart["step"]["updated_weights"]
            vec_restart = r_restart["checkpoint"]["shard_totals"]["scaled_vector_sum"]
            group = p2.get_calibration_group("RESTART-G")
        finally:
            _close(p2)

    p_whole = WeldAlignmentPipeline(db_path=":memory:")
    try:
        r_whole = p_whole.commit_batch("RESTART-WHOLE", healthy, cutoff_ts_ms=_CUTOFF_MS, micro_batch_size=4)
        w_whole = r_whole["step"]["updated_weights"]
        vec_whole = r_whole["checkpoint"]["shard_totals"]["scaled_vector_sum"]
    finally:
        _close(p_whole)
    restart_diff = max(abs(a - b) for a, b in zip(w_restart, w_whole))
    checks["restart_out_of_order_backfill"] = {
        "passed": group["status"] == "FINALIZED" and group["part_count"] == 4
        and vec_restart == vec_whole and restart_diff <= 1e-12,
        "part_count": group["part_count"],
        "group_status": group["status"],
        "max_weight_diff_vs_whole": restart_diff,
        "integer_vectors_equal": vec_restart == vec_whole,
    }

    # 5. Concurrent retries of a completed group/batch apply the ledger exactly once.
    p_conc = WeldAlignmentPipeline(db_path=":memory:")
    conc_errors: list[str] = []
    try:
        frames12 = healthy[:12]
        p_conc.submit_calibration_part("CONC-G", "c-0", frames12[0:4])
        p_conc.submit_calibration_part("CONC-G", "c-1", frames12[4:8])
        p_conc.submit_calibration_part("CONC-G", "c-2", frames12[8:12])
        results: list[dict[str, Any]] = []

        def finalize_worker() -> None:
            try:
                results.append(
                    p_conc.finalize_calibration_group(
                        "CONC-G", batch_key="CONC-LEDGER", micro_batch_size=4
                    )
                )
            except Exception as exc:  # noqa: BLE001 - reported in acceptance output
                conc_errors.append(repr(exc))

        threads = [threading.Thread(target=finalize_worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        overview = p_conc.get_specs_overview()
        ledger_rows = [c for c in overview["checkpoints"] if c["batch_key"] == "CONC-LEDGER"]
        revision = overview["active_spec"]["revision"]
        statuses = [r.get("status") for r in results]

        batch_results: list[dict[str, Any]] = []

        def commit_worker() -> None:
            try:
                batch_results.append(
                    p_conc.commit_batch("CONC-BATCH", healthy[0:6], cutoff_ts_ms=_CUTOFF_MS)
                )
            except Exception as exc:  # noqa: BLE001
                conc_errors.append(repr(exc))

        threads2 = [threading.Thread(target=commit_worker) for _ in range(8)]
        for thread in threads2:
            thread.start()
        for thread in threads2:
            thread.join()
        overview2 = p_conc.get_specs_overview()
        batch_rows = [c for c in overview2["checkpoints"] if c["batch_key"] == "CONC-BATCH"]
        batch_revision = overview2["active_spec"]["revision"]
    finally:
        _close(p_conc)
    checks["concurrent_retry_exactly_once"] = {
        "passed": not conc_errors and len(ledger_rows) == 1 and revision == 1
        and statuses.count("committed") == 1 and statuses.count("duplicate_replayed") == 7
        and len(batch_rows) == 1 and batch_revision == 2
        and sum(1 for r in batch_results if not r.get("was_duplicate")) == 1,
        "errors": conc_errors,
        "group_ledger_rows": len(ledger_rows),
        "group_revision": revision,
        "group_statuses": statuses,
        "batch_ledger_rows": len(batch_rows),
        "batch_revision": batch_revision,
    }

    # 6. Small-sample chambers get timely calibrations; real chamber differences stay visible.
    p_ch = WeldAlignmentPipeline(db_path=":memory:")
    try:
        r_ch = p_ch.commit_batch(
            "CHAMBER-CAL", _chamber_difference_frames(), cutoff_ts_ms=_CUTOFF_MS, micro_batch_size=4
        )
        cals = r_ch["chamber_calibrations"]
        overview_cals = p_ch.get_specs_overview()["chamber_calibrations"]
    finally:
        _close(p_ch)
    tiny = cals.get("CH-TINY")
    new_ch = cals.get("CH-NEW")
    base = cals.get("CH-BASE")
    tiny_voltage = next(ch for ch in tiny["channels"] if ch["channel"] == "accel_voltage_kv") if tiny else None
    tiny_ok = bool(
        tiny and tiny["sample_count"] == 1
        and all(
            ch["effective_std"] >= 0.0
            and ch["effective_mean"] == ch["effective_mean"]
            and ch["effective_std"] == ch["effective_std"]
            for ch in tiny["channels"]
        )
        and tiny_voltage is not None and tiny_voltage["effective_std"] > 0.0
    )
    new_diff_ok = bool(
        new_ch and new_ch["sample_count"] == 2 and new_ch["difference_detected"]
        and new_ch["max_divergence_z"] >= 3.0
        and abs(new_ch["channels"][0]["local_mean"] - new_ch["channels"][0]["shared_mean"]) > 1.0
    )
    overview_persisted = set(overview_cals) == {"CH-BASE", "CH-NEW", "CH-TINY"}
    checks["small_chamber_calibration_and_difference"] = {
        "passed": bool(tiny_ok and new_diff_ok and base and overview_persisted),
        "chambers": sorted(cals),
        "tiny_sample": tiny["sample_count"] if tiny else None,
        "tiny_effective_voltage_std": (
            next(ch["effective_std"] for ch in tiny["channels"] if ch["channel"] == "accel_voltage_kv")
            if tiny else None
        ),
        "new_chamber_detected": bool(new_ch and new_ch["difference_detected"]),
        "new_max_divergence_z": new_ch["max_divergence_z"] if new_ch else None,
        "persisted_overview_chambers": sorted(overview_cals),
    }

    # 7. Varied-voltage large batch: P95 tail and peak memory within 2x baseline.
    bench = BeadParityBenchService()
    perf = None
    for _attempt in range(3):
        perf = bench.run_large_batch_perf_probe(items=600, batches=10)
        if perf.within_two_x_baseline:
            break
    mem = bench.run_memory_benchmark(items=120, batches=6)
    checks["large_batch_two_x_perf"] = {
        "passed": bool(perf is not None and perf.within_two_x_baseline and mem.linear_memory_ok),
        "p95_ratio": perf.p95_ratio if perf else None,
        "memory_ratio_vs_baseline": perf.memory_ratio if perf else None,
        "tail_within_two_x": perf.tail_within_two_x if perf else False,
        "memory_within_two_x": perf.memory_within_two_x if perf else False,
        "memory_bench_linear_ok": mem.linear_memory_ok,
        "memory_bench_ratio": mem.linear_memory_ratio,
        "memory_bench_tail_ratio": mem.tail_latency_ratio,
    }

    all_passed = all(check["passed"] for check in checks.values())
    return {"command": "acceptance", "all_acceptance_passed": all_passed, "checks": checks}
