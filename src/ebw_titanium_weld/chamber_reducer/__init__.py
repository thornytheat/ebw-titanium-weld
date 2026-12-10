"""Fixed-scale 10^12 integer dyadic-tree accumulator across weld chambers."""

from .contracts import (
    FIXED_SCALE,
    ChamberAccumulatorSnapshot,
    ChamberContribution,
    ChamberShardTotals,
    SpecVersionFenceError,
)
from .service import (
    ChamberDyadicReducer,
    dequantize_fixed,
    merge_shard_totals,
    quantize_fixed,
)

__all__ = [
    "FIXED_SCALE",
    "ChamberAccumulatorSnapshot",
    "ChamberContribution",
    "ChamberDyadicReducer",
    "ChamberShardTotals",
    "SpecVersionFenceError",
    "dequantize_fixed",
    "merge_shard_totals",
    "quantize_fixed",
]
