"""Vacuum electron-beam pulse seam frame ingestion subpackage."""

from .contracts import (
    IntakePolicy,
    IntakeResult,
    RejectedPulse,
    SeamPulseFrame,
)
from .service import (
    SeamPulseIntakeService,
    canonical_frame_key,
    compute_active_digest,
)

__all__ = [
    "IntakePolicy",
    "IntakeResult",
    "RejectedPulse",
    "SeamPulseFrame",
    "SeamPulseIntakeService",
    "canonical_frame_key",
    "compute_active_digest",
]
