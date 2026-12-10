"""Multi-mode parity probe, fault replay, and tracemalloc linear-memory benchmark."""

from .contracts import (
    FaultReplayReport,
    LargeBatchPerfReport,
    MemoryBenchReport,
    ModeParitySnapshot,
    ParityProbeReport,
)
from .service import (
    BeadParityBenchService,
    generate_synthetic_weld_frames,
    generate_voltage_varied_frames,
)

__all__ = [
    "BeadParityBenchService",
    "FaultReplayReport",
    "LargeBatchPerfReport",
    "MemoryBenchReport",
    "ModeParitySnapshot",
    "ParityProbeReport",
    "generate_synthetic_weld_frames",
    "generate_voltage_varied_frames",
]
