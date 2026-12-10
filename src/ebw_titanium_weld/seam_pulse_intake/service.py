"""Causal window filtering, tack-weld mask isolation, and canonical ordering."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from .contracts import IntakePolicy, IntakeResult, RejectedPulse, SeamPulseFrame


def canonical_frame_key(frame: SeamPulseFrame) -> tuple[str, int, float, int, str]:
    """Deterministic ordering key across chamber, pass, station, timestamp, and id."""
    return (
        frame.chamber_id,
        frame.pass_no,
        frame.station_mm,
        frame.pulse_ts_ms,
        frame.frame_id,
    )


def _frame_fingerprint(frame: SeamPulseFrame) -> str:
    payload = json.dumps(frame.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_active_digest(frames: Sequence[SeamPulseFrame]) -> str:
    """Compute a deterministic digest over canonicalized active seam frames."""
    ordered = sorted(frames, key=canonical_frame_key)
    hasher = hashlib.sha256()
    for frame in ordered:
        hasher.update(_frame_fingerprint(frame).encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


class SeamPulseIntakeService:
    """Ingests raw electron-beam seam pulses with strict causal and mask isolation."""

    def __init__(self, default_policy: IntakePolicy | None = None) -> None:
        self._default_policy = default_policy or IntakePolicy()

    def parse_raw_frames(self, raw_items: Iterable[dict[str, object]]) -> list[SeamPulseFrame]:
        parsed: list[SeamPulseFrame] = []
        for item in raw_items:
            if isinstance(item, SeamPulseFrame):
                parsed.append(item)
            else:
                parsed.append(SeamPulseFrame.from_dict(dict(item)))
        return parsed

    def _validate_physical_bounds(
        self,
        frame: SeamPulseFrame,
        policy: IntakePolicy,
    ) -> str | None:
        if not frame.frame_id.strip():
            return "empty_frame_id"
        if not frame.chamber_id.strip():
            return "empty_chamber_id"
        if frame.pass_no < 1:
            return "invalid_pass_no"
        if frame.spec_version < 1:
            return "invalid_spec_version"
        if frame.pulse_ts_ms < policy.min_ts_ms:
            return "timestamp_below_min"
        if policy.cutoff_ts_ms is not None and frame.pulse_ts_ms > policy.cutoff_ts_ms:
            return "future_timestamp"

        numeric_fields = (
            ("station_mm", frame.station_mm),
            ("beam_current_ma", frame.beam_current_ma),
            ("accel_voltage_kv", frame.accel_voltage_kv),
            ("focus_coil_ma", frame.focus_coil_ma),
            ("travel_speed_mms", frame.travel_speed_mms),
            ("measured_depth_mm", frame.measured_depth_mm),
            ("target_depth_mm", frame.target_depth_mm),
            ("vapor_plume_index", frame.vapor_plume_index),
        )
        for field_name, value in numeric_fields:
            if not math.isfinite(value):
                return f"non_finite_{field_name}"

        if not policy.allow_negative_station and frame.station_mm < 0.0:
            return "negative_station"
        if frame.vapor_plume_index < 0.0:
            return "negative_vapor_plume"

        if frame.is_active_seam():
            if frame.travel_speed_mms < policy.min_travel_speed_mms:
                return "travel_speed_too_low"
            if frame.beam_current_ma < 0.0 or frame.beam_current_ma > policy.max_beam_current_ma:
                return "beam_current_out_of_range"
            if frame.accel_voltage_kv < 0.0 or frame.accel_voltage_kv > policy.max_accel_voltage_kv:
                return "accel_voltage_out_of_range"
            if frame.measured_depth_mm < 0.0 or frame.target_depth_mm <= 0.0:
                return "invalid_depth_reading"
        return None

    def ingest(
        self,
        frames: Iterable[SeamPulseFrame | dict[str, object]],
        policy: IntakePolicy | None = None,
    ) -> IntakeResult:
        """Filter future timestamps, isolate tack-weld/invalid masks, and sort canonically."""
        active_policy = policy or self._default_policy
        materialized = self.parse_raw_frames(frames)

        seen_fingerprints: dict[str, str] = {}
        active_bucket: list[SeamPulseFrame] = []
        masked_bucket: list[SeamPulseFrame] = []
        rejected: list[RejectedPulse] = []
        duplicate_count = 0

        for frame in materialized:
            violation = self._validate_physical_bounds(frame, active_policy)
            if violation is not None:
                rejected.append(
                    RejectedPulse(
                        frame_id=frame.frame_id,
                        chamber_id=frame.chamber_id,
                        pulse_ts_ms=frame.pulse_ts_ms,
                        reason=violation,
                        detail=f"frame rejected by intake guard: {violation}",
                    )
                )
                continue

            fp = _frame_fingerprint(frame)
            prev_fp = seen_fingerprints.get(frame.frame_id)
            if prev_fp is not None:
                if prev_fp == fp:
                    duplicate_count += 1
                else:
                    rejected.append(
                        RejectedPulse(
                            frame_id=frame.frame_id,
                            chamber_id=frame.chamber_id,
                            pulse_ts_ms=frame.pulse_ts_ms,
                            reason="duplicate_frame_conflict",
                            detail="conflicting payload for identical frame_id",
                        )
                    )
                continue
            seen_fingerprints[frame.frame_id] = fp

            if not frame.is_active_seam():
                masked_bucket.append(frame)
            else:
                active_bucket.append(frame)

        active_sorted = tuple(sorted(active_bucket, key=canonical_frame_key))
        masked_sorted = tuple(sorted(masked_bucket, key=canonical_frame_key))
        rejected_sorted = tuple(
            sorted(
                rejected,
                key=lambda r: (r.chamber_id, r.pulse_ts_ms, r.frame_id, r.reason),
            )
        )
        chambers = tuple(sorted({f.chamber_id for f in active_sorted}))
        digest = compute_active_digest(active_sorted)

        return IntakeResult(
            active_frames=active_sorted,
            masked_frames=masked_sorted,
            rejected=rejected_sorted,
            duplicate_count=duplicate_count,
            active_digest=digest,
            chambers_seen=chambers,
        )

    def split_by_chamber(
        self,
        frames: Sequence[SeamPulseFrame],
    ) -> dict[str, tuple[SeamPulseFrame, ...]]:
        """Partition canonicalized active frames by vacuum chamber identifier."""
        grouped: dict[str, list[SeamPulseFrame]] = {}
        for frame in sorted(frames, key=canonical_frame_key):
            if frame.is_active_seam():
                grouped.setdefault(frame.chamber_id, []).append(frame)
        return {cid: tuple(items) for cid, items in sorted(grouped.items())}

    def partition_micro_batches(
        self,
        frames: Sequence[SeamPulseFrame],
        micro_batch_size: int,
    ) -> list[tuple[SeamPulseFrame, ...]]:
        """Slice frames into deterministic micro-batches without dropping any record."""
        if micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        ordered = list(frames)
        return [
            tuple(ordered[idx : idx + micro_batch_size])
            for idx in range(0, len(ordered), micro_batch_size)
        ]
