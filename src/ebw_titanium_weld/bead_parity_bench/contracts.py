"""Data contracts for parity verification, fault replay, and memory probing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeParitySnapshot:
    """Numerical summary recorded for one execution mode during parity probing."""

    mode: str
    active_frames: int
    scaled_grad_sum: tuple[int, ...]
    scaled_weight_sum: int
    mean_loss: float
    updated_weights: tuple[float, ...]
    max_weight_diff_vs_full: float
    max_scaled_int_diff_vs_full: int

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "active_frames": self.active_frames,
            "scaled_grad_sum": list(self.scaled_grad_sum),
            "scaled_weight_sum": self.scaled_weight_sum,
            "mean_loss": self.mean_loss,
            "updated_weights": list(self.updated_weights),
            "max_weight_diff_vs_full": self.max_weight_diff_vs_full,
            "max_scaled_int_diff_vs_full": self.max_scaled_int_diff_vs_full,
        }


@dataclass(frozen=True)
class ParityProbeReport:
    """Comparison across single, micro, full, shuffled, multi-chamber, and padded runs."""

    all_modes_equivalent: bool
    max_weight_diff: float
    max_scaled_int_diff: int
    modes: tuple[ModeParitySnapshot, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_modes_equivalent": self.all_modes_equivalent,
            "max_weight_diff": self.max_weight_diff,
            "max_scaled_int_diff": self.max_scaled_int_diff,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end verification of parity plus stale-version, retraction, and rollback guards."""

    parity: ParityProbeReport
    stale_spec_rejected: bool
    idempotent_replay_detected: bool
    retraction_bit_exact: bool
    rollback_isolated_downstream: bool
    all_checks_passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "parity": self.parity.to_dict(),
            "stale_spec_rejected": self.stale_spec_rejected,
            "idempotent_replay_detected": self.idempotent_replay_detected,
            "retraction_bit_exact": self.retraction_bit_exact,
            "rollback_isolated_downstream": self.rollback_isolated_downstream,
            "all_checks_passed": self.all_checks_passed,
        }


@dataclass(frozen=True)
class MemoryBenchReport:
    """Throughput, latency percentile, and tracemalloc linear-memory probe metrics."""

    items: int
    batches: int
    total_elapsed_ms: float
    throughput_items_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    linear_memory_ratio: float
    linear_memory_ok: bool
    tail_latency_ratio: float = 0.0
    tail_within_two_x: bool = True
    memory_within_two_x: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "linear_memory_ratio": round(self.linear_memory_ratio, 3),
            "linear_memory_ok": self.linear_memory_ok,
            "tail_latency_ratio": round(self.tail_latency_ratio, 4),
            "tail_within_two_x": self.tail_within_two_x,
            "memory_within_two_x": self.memory_within_two_x,
        }


@dataclass(frozen=True)
class LargeBatchPerfReport:
    """Tail-latency and peak-memory comparison of voltage-varied large batches vs baseline."""

    items: int
    batches: int
    voltage_spread_kv: float
    baseline_p50_ms: float
    baseline_p95_ms: float
    baseline_peak_kb: float
    stress_p50_ms: float
    stress_p95_ms: float
    stress_peak_kb: float
    p95_ratio: float
    memory_ratio: float
    tail_within_two_x: bool
    memory_within_two_x: bool
    within_two_x_baseline: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "command": "perf",
            "items": self.items,
            "batches": self.batches,
            "voltage_spread_kv": self.voltage_spread_kv,
            "baseline_p50_ms": round(self.baseline_p50_ms, 4),
            "baseline_p95_ms": round(self.baseline_p95_ms, 4),
            "baseline_peak_kb": round(self.baseline_peak_kb, 2),
            "stress_p50_ms": round(self.stress_p50_ms, 4),
            "stress_p95_ms": round(self.stress_p95_ms, 4),
            "stress_peak_kb": round(self.stress_peak_kb, 2),
            "p95_ratio": round(self.p95_ratio, 4),
            "memory_ratio": round(self.memory_ratio, 4),
            "tail_within_two_x": self.tail_within_two_x,
            "memory_within_two_x": self.memory_within_two_x,
            "within_two_x_baseline": self.within_two_x_baseline,
        }
