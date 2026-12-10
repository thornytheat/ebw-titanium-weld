"""Command-line entry point for demo, bench, fault-replay, and serve subcommands."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from ebw_titanium_weld.bead_parity_bench.service import (
    BeadParityBenchService,
    generate_synthetic_weld_frames,
)
from ebw_titanium_weld.acceptance import run_narrative_acceptance
from ebw_titanium_weld.http_api import create_http_server
from ebw_titanium_weld.pipeline import WeldAlignmentPipeline


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def _load_sample_payloads() -> list[dict[str, Any]]:
    sample_dir = _default_sample_dir()
    loaded: list[dict[str, Any]] = []
    for name in ("ti_hull_pass_a.json", "ti_hull_pass_b.json"):
        candidate = sample_dir / name
        if candidate.is_file():
            loaded.append(json.loads(candidate.read_text(encoding="utf-8")))
    return loaded


def run_demo() -> dict[str, Any]:
    """Execute end-to-end alignment over sample titanium hull passes and emit diagnostics."""
    pipeline = WeldAlignmentPipeline(db_path=":memory:")
    try:
        samples = _load_sample_payloads()
        commits: list[dict[str, Any]] = []
        if samples:
            for idx, payload in enumerate(samples, start=1):
                batch_key = f"{payload.get('hull_lot', 'LOT')}-{payload.get('pass_id', idx)}"
                res = pipeline.commit_batch(
                    batch_key=batch_key,
                    raw_frames=payload["frames"],
                    cutoff_ts_ms=payload.get("cutoff_ts_ms"),
                    micro_batch_size=3,
                )
                commits.append(res)
        else:
            synth = generate_synthetic_weld_frames(16, spec_version=1)
            res = pipeline.commit_batch(
                batch_key="DEMO-SYNTH-PASS-01",
                raw_frames=synth,
                cutoff_ts_ms=max(f.pulse_ts_ms for f in synth),
                micro_batch_size=4,
            )
            commits.append(res)

        overview = pipeline.get_specs_overview()
        return {
            "command": "demo",
            "commits_processed": len(commits),
            "active_spec_version": overview["active_spec"]["spec_version"],
            "active_revision": overview["active_spec"]["revision"],
            "quarantine_count": overview["quarantine_count"],
            "updated_weights": overview["active_spec"]["weights"],
            "chamber_calibrations": overview.get("chamber_calibrations", {}),
            "commits": commits,
        }
    finally:
        pipeline.close()


def run_bench(items: int, batches: int) -> dict[str, Any]:
    """Run throughput, p95 latency, and tracemalloc linear-memory benchmark."""
    bench = BeadParityBenchService()
    report = bench.run_memory_benchmark(items=items, batches=batches)
    return {
        "command": "bench",
        **report.to_dict(),
    }


def run_perf(items: int, batches: int) -> dict[str, Any]:
    """Run the voltage-varied large-batch 2x tail/memory baseline probe."""
    bench = BeadParityBenchService()
    report = bench.run_large_batch_perf_probe(items=items, batches=batches)
    return report.to_dict()


def run_acceptance() -> dict[str, Any]:
    """Run the seven narrative hardening acceptance scenarios."""
    return run_narrative_acceptance()


def run_fault_replay() -> dict[str, Any]:
    """Run 6-mode parity probe and stale-version, retraction, and rollback fault replay."""
    bench = BeadParityBenchService()
    report = bench.run_fault_replay()
    return {
        "command": "fault-replay",
        **report.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ebw_titanium_weld",
        description="Vacuum electron-beam titanium hull weld alignment CLI.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    subparsers.add_parser("demo", help="Run sample titanium weld alignment diagnostics.")

    bench_parser = subparsers.add_parser("bench", help="Run throughput and memory probe.")
    bench_parser.add_argument("--items", type=int, default=400, help="Total pulse frames.")
    bench_parser.add_argument("--batches", type=int, default=10, help="Micro-batch count.")

    perf_parser = subparsers.add_parser(
        "perf", help="Voltage-varied large-batch P95 tail and peak-memory 2x baseline probe."
    )
    perf_parser.add_argument("--items", type=int, default=2000, help="Total pulse frames per leg.")
    perf_parser.add_argument("--batches", type=int, default=20, help="Micro-batch count.")

    subparsers.add_parser(
        "fault-replay",
        help="Run 6-mode numerical parity and fault isolation replay.",
    )

    subparsers.add_parser(
        "acceptance",
        help="Run narrative acceptance scenarios (spatter parity, group backfill, concurrency, chambers, perf).",
    )

    serve_parser = subparsers.add_parser("serve", help="Start HTTP API server.")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument(
        "--db-path",
        type=str,
        default=os.environ.get("EBW_DB_PATH", ":memory:"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        print(
            json.dumps(
                run_bench(items=args.items, batches=args.batches),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.subcommand == "perf":
        print(
            json.dumps(
                run_perf(items=args.items, batches=args.batches),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.subcommand == "acceptance":
        result = run_acceptance()
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["all_acceptance_passed"] else 1
    if args.subcommand == "fault-replay":
        result = run_fault_replay()
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["all_checks_passed"] else 1
    if args.subcommand == "serve":
        pipeline = WeldAlignmentPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
