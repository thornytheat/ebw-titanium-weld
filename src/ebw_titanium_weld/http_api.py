"""Standard-library ThreadingHTTPServer and JSON router for titanium weld alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from ebw_titanium_weld.beam_param_step.contracts import GradientFenceError
from ebw_titanium_weld.chamber_reducer.contracts import SpecVersionFenceError
from ebw_titanium_weld.pipeline import WeldAlignmentPipeline
from ebw_titanium_weld.spatter_drift_gate.contracts import StaleSpecVersionError
from ebw_titanium_weld.weld_state_journal.contracts import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
)

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active spec check"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP endpoints"},
    {"method": "GET", "path": "/api/v1/welds/specs", "summary": "Inspect weld specs and checkpoints"},
    {"method": "GET", "path": "/api/v1/welds/chamber-calibrations", "summary": "Inspect per-chamber shrinkage calibrations and divergence flags"},
    {"method": "POST", "path": "/api/v1/welds/commit", "summary": "Commit a titanium seam pulse batch"},
    {"method": "POST", "path": "/api/v1/welds/calibration-part", "summary": "Durably submit one out-of-order calibration micro-batch part"},
    {"method": "POST", "path": "/api/v1/welds/calibration-finalize", "summary": "Merge calibration group parts and apply one equivalent step"},
    {"method": "GET", "path": "/api/v1/welds/calibration-groups", "summary": "Inspect calibration groups and their micro-batch parts"},
    {"method": "POST", "path": "/api/v1/welds/rollback", "summary": "Roll back active weld spec version"},
    {"method": "POST", "path": "/api/v1/welds/retract", "summary": "Retract a committed seam batch"},
)


class WeldApiRouter:
    """Framework-free JSON request dispatcher for the titanium weld pipeline."""

    def __init__(self, pipeline: WeldAlignmentPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed_url = urlparse(raw_path)
        path = parsed_url.path.rstrip("/") or "/"
        query = parse_qs(parsed_url.query)
        verb = method.upper()
        payload = body or {}

        try:
            if verb == "GET" and path == "/healthz":
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "ebw_titanium_weld",
                    "active_spec_version": self._pipeline.active_spec_version,
                }
            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
            if verb == "GET" and path == "/api/v1/welds/specs":
                return HTTPStatus.OK, self._pipeline.get_specs_overview()

            if verb == "GET" and path == "/api/v1/welds/chamber-calibrations":
                batch_key = (query.get("batch_key") or [None])[0]
                return HTTPStatus.OK, {
                    "batch_key": batch_key,
                    "chamber_calibrations": self._pipeline.get_chamber_calibrations(batch_key),
                }

            if verb == "GET" and path == "/api/v1/welds/calibration-groups":
                group_key = (query.get("group_key") or [None])[0]
                if group_key:
                    return HTTPStatus.OK, {"group": self._pipeline.get_calibration_group(group_key)}
                return HTTPStatus.OK, {"groups": self._pipeline.list_calibration_groups()}

            if verb == "POST" and path == "/api/v1/welds/calibration-part":
                group_key = str(payload.get("group_key", "")).strip()
                part_key = str(payload.get("part_key", "")).strip()
                frames = payload.get("frames")
                if not group_key or not part_key or not isinstance(frames, list):
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "invalid_request",
                        "detail": "group_key, part_key (str) and frames (list) are required",
                    }
                cutoff = payload.get("cutoff_ts_ms")
                result = self._pipeline.submit_calibration_part(
                    group_key=group_key,
                    part_key=part_key,
                    raw_frames=frames,
                    cutoff_ts_ms=None if cutoff is None else int(cutoff),
                )
                code = HTTPStatus.CREATED if result.get("inserted") else HTTPStatus.OK
                return code, result

            if verb == "POST" and path == "/api/v1/welds/calibration-finalize":
                group_key = str(payload.get("group_key", "")).strip()
                if not group_key:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "invalid_request",
                        "detail": "group_key (str) is required",
                    }
                cutoff = payload.get("cutoff_ts_ms")
                mb_size = payload.get("micro_batch_size")
                exp_rev = payload.get("expected_revision")
                batch_key = payload.get("batch_key")
                result = self._pipeline.finalize_calibration_group(
                    group_key,
                    batch_key=None if batch_key is None else str(batch_key),
                    micro_batch_size=None if mb_size is None else int(mb_size),
                    cutoff_ts_ms=None if cutoff is None else int(cutoff),
                    expected_revision=None if exp_rev is None else int(exp_rev),
                )
                code = HTTPStatus.OK if result.get("was_duplicate") else HTTPStatus.CREATED
                return code, result

            if verb == "POST" and path == "/api/v1/welds/commit":
                batch_key = str(payload.get("batch_key", "")).strip()
                frames = payload.get("frames")
                if not batch_key or not isinstance(frames, list):
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "invalid_request",
                        "detail": "batch_key (str) and frames (list) are required",
                    }
                # Optional durable micro-batch group transport over the commit endpoint.
                group_key = payload.get("group_key") or payload.get("calibration_group") or payload.get("batch_group")
                part_key = payload.get("part_key") or payload.get("micro_batch_key") or payload.get("shard_key")
                finalize_flag = payload.get("finalize_group", payload.get("finalize", payload.get("complete", False)))
                if group_key and part_key:
                    cutoff = payload.get("cutoff_ts_ms")
                    result = self._pipeline.submit_calibration_part(
                        group_key=str(group_key).strip(),
                        part_key=str(part_key).strip(),
                        raw_frames=frames,
                        cutoff_ts_ms=None if cutoff is None else int(cutoff),
                    )
                    return (
                        HTTPStatus.CREATED if result.get("inserted") else HTTPStatus.OK,
                        result,
                    )
                if group_key and bool(finalize_flag):
                    cutoff = payload.get("cutoff_ts_ms")
                    mb_size = payload.get("micro_batch_size")
                    exp_rev = payload.get("expected_revision")
                    result = self._pipeline.finalize_calibration_group(
                        str(group_key).strip(),
                        batch_key=batch_key or None,
                        micro_batch_size=None if mb_size is None else int(mb_size),
                        cutoff_ts_ms=None if cutoff is None else int(cutoff),
                        expected_revision=None if exp_rev is None else int(exp_rev),
                    )
                    return (
                        HTTPStatus.OK if result.get("was_duplicate") else HTTPStatus.CREATED,
                        result,
                    )
                cutoff = payload.get("cutoff_ts_ms")
                mb_size = payload.get("micro_batch_size")
                exp_rev = payload.get("expected_revision")
                result = self._pipeline.commit_batch(
                    batch_key=batch_key,
                    raw_frames=frames,
                    cutoff_ts_ms=None if cutoff is None else int(cutoff),
                    micro_batch_size=None if mb_size is None else int(mb_size),
                    expected_revision=None if exp_rev is None else int(exp_rev),
                )
                code = HTTPStatus.OK if result.get("was_duplicate") else HTTPStatus.CREATED
                return code, result

            if verb == "POST" and path == "/api/v1/welds/rollback":
                if "target_spec_version" not in payload:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "invalid_request",
                        "detail": "target_spec_version (int) is required",
                    }
                target_v = int(payload["target_spec_version"])
                reason = str(payload.get("reason", "api_rollback"))
                result = self._pipeline.rollback_to_spec(
                    target_spec_version=target_v,
                    reason=reason,
                )
                return HTTPStatus.OK, result

            if verb == "POST" and path == "/api/v1/welds/retract":
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "invalid_request",
                        "detail": "batch_key (str) is required",
                    }
                reason = str(payload.get("reason", "api_retraction"))
                result = self._pipeline.retract_batch(batch_key=batch_key, reason=reason)
                return HTTPStatus.OK, result

            return HTTPStatus.NOT_FOUND, {
                "error": "not_found",
                "detail": f"no route for {verb} {path}",
            }

        except (
            ConcurrencyConflictError,
            IdempotencyConflictError,
            StaleSpecVersionError,
            GradientFenceError,
            SpecVersionFenceError,
        ) as exc:
            return HTTPStatus.CONFLICT, {
                "error": type(exc).__name__,
                "detail": str(exc),
            }
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {
                "error": "resource_not_found",
                "detail": str(exc),
            }
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {
                "error": "validation_error",
                "detail": str(exc),
            }


def create_http_server(
    host: str,
    port: int,
    pipeline: WeldAlignmentPipeline,
) -> ThreadingHTTPServer:
    """Bind a ThreadingHTTPServer serving the titanium weld JSON API."""
    router = WeldApiRouter(pipeline)

    class WeldApiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, data = router.dispatch("GET", self.path)
            self._send_json(code, data)

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "invalid_json", "detail": str(exc)},
                )
                return
            code, data = router.dispatch("POST", self.path, parsed)
            self._send_json(code, data)

    return ThreadingHTTPServer((host, port), WeldApiHandler)
