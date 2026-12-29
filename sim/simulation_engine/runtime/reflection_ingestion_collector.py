"""Envelope-only Simulation producer for Reflection Signals v2."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator, Mapping

from simulation_engine.contracts.contract import (
    ensure_run_layout,
    simulation_engine_reflection_signals_capture_path,
    simulation_engine_reflection_signals_path,
    simulation_engine_stage_paths,
)
from simulation_engine.contracts.reflection_v2_contract import (
    REFLECTION_CAPTURE_SCHEMA_VERSION,
    REFLECTION_COLLECTOR_SCHEMA_VERSION,
    REFLECTION_INPUT_SCHEMA_VERSION,
    ReflectionV2ContractError,
    canonical_json_sha256,
    check_reflection_capture_schema,
    load_vendored_contract_manifest,
    _project_envelope_decision_view,
    validate_reflection_capture_payload,
    validate_reflection_decision_envelope,
    check_reflection_signals_payload,
)


_MAX_REJECTION_DETAILS = 100
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)(?:\bauthorization\b\s*[:=]\s*(?:bearer\s+)?[^\s,;]+"
    r"|\b(?:api[_-]?key|client[_-]?secret|credential|password|"
    r"private[_-]?key|access[_-]?token|refresh[_-]?token)\b"
    r"\s*[:=]\s*[^\s,;]+|\bbearer\s+[A-Za-z0-9._~+/=-]+)"
)
_PRIVATE_KEYS = {
    "api_key",
    "authorization",
    "bearer",
    "client_secret",
    "credentials",
    "credential",
    "embedding",
    "embeddings",
    "password",
    "private_key",
    "raw_prompt",
    "raw_response",
    "retrieval",
    "secret",
    "token",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _clean_error(value: Any, limit: int = 512) -> str:
    text = " ".join(str(value or type(value).__name__).split())
    text = _CREDENTIAL_ASSIGNMENT.sub("[REDACTED]", text)
    return (text or type(value).__name__)[:limit]


def _owned_json(value):
    """Apply the collector's JSON-copy semantics to an exclusively owned tree."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _owned_json(item)
    elif isinstance(value, dict):
        # JSON export historically sorted keys and normalized non-string keys.
        if any(type(key) is not str for key in value):
            return _json_copy(value)
        previous = None
        for key, item in value.items():
            if previous is not None and key < previous:
                return {name: _owned_json(value[name]) for name in sorted(value)}
            value[key] = _owned_json(item)
            previous = key
    elif value is not None and type(value) not in (bool, int, str):
        return _json_copy(value)
    return value


def _json_copy(value: Any) -> Any:
    return json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def _identity_key(value: Any) -> tuple[str, str]:
    return (
        type(value).__name__,
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
    )


def _redact_safe_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = key.casefold().replace("-", "_").strip()
            if (
                normalized in _PRIVATE_KEYS
                or "retrieval" in normalized
                or normalized.endswith(("_token", "_api_key"))
            ):
                continue
            output[key] = _redact_safe_value(item)
        return output
    if isinstance(value, (list, tuple)):
        return [_redact_safe_value(item) for item in value]
    if isinstance(value, str):
        return _CREDENTIAL_ASSIGNMENT.sub("[REDACTED]", value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


class _HashingFile(io.FileIO):
    """Hash actual file writes, below the text encoding and buffering layers."""

    def __init__(self, descriptor: int) -> None:
        super().__init__(descriptor, "wb")
        self.digest = hashlib.sha256()

    def write(self, data):
        count = super().write(data)
        self.digest.update(memoryview(data)[:count])
        return count


def _atomic_write_json(
    path: Path, payload: Any, *, fingerprint: bool = True,
) -> tuple[str, int] | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        hashed = _HashingFile(descriptor) if fingerprint else None
        stream = (io.TextIOWrapper(io.BufferedWriter(hashed), encoding="utf-8")
                  if hashed is not None else os.fdopen(descriptor, "w", encoding="utf-8"))
        with stream as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            result = (hashed.digest.hexdigest(), hashed.tell()) if hashed is not None else None
        os.replace(temporary_path, path)
        return result
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


class ReflectionIngestionCollector:
    """Validate and persist immutable Agent reflection envelopes."""

    def __init__(
        self,
        *,
        repo_root: str | Path,
        run_id: str,
        enabled: bool = True,
        write_incremental: bool = True,
        include_simulation_context: bool = True,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        self.repo_root = Path(repo_root).resolve()
        self.run_id = run_id.strip()
        self.enabled = bool(enabled)
        self.write_incremental = bool(write_incremental)
        self.include_simulation_context = bool(include_simulation_context)

        self.started_at = _utc_now()
        self.finalized_at: str | None = None
        self.finalized_status = ""
        self._begin_run_result: dict[str, Any] | None = None
        self._registered_agent_ids: set[tuple[str, str]] = set()
        self._capture_sequence = 0
        self._docking_capture_sequence = 0
        self._docking_rows: list[dict[str, Any]] = []
        self._open_tokens: dict[str, dict[str, Any]] = {}
        self._capture_events: list[dict[str, Any]] = []
        self._accepted: list[dict[str, Any]] = []
        self._seen_context_ids: set[str] = set()
        self._rejected_envelope_count = 0
        self._missing_envelope_count = 0
        self._duplicate_decision_context_count = 0
        self._raw_write_failed = False
        self._canonical_write_failed = False
        self._quarantine_failed = False
        self._active_stale_artifact_present = False
        self._stale_artifacts_quarantined: list[dict[str, str]] = []
        self._collector_errors: list[dict[str, str]] = []
        self._candidate_payload: dict[str, Any] | None = None
        self._candidate_error: str | None = None
        self._canonical_ready = False
        self._canonical_withheld_reason = ""
        self._saved_raw = False
        self._saved_canonical = False
        # Join batching (see batch_incremental_writes): nesting depth and
        # whether a record inside the batch asked for a raw export.
        self._incremental_batch_depth = 0
        self._incremental_batch_dirty = False
        try:
            manifest = load_vendored_contract_manifest()
            self.contract_revision = manifest[
                "current_simulation_producer_revision"
            ]
            self._manifest_verified = True
        except Exception as exc:
            self.contract_revision = "sha256:" + "0" * 64
            self._manifest_verified = False
            self._collector_errors.append(
                {
                    "code": "manifest_verification_failed",
                    "message": _clean_error(exc),
                }
            )

    @property
    def raw_path(self) -> Path:
        return simulation_engine_reflection_signals_capture_path(
            self.repo_root,
            self.run_id,
        )

    @property
    def canonical_path(self) -> Path:
        return simulation_engine_reflection_signals_path(
            self.repo_root,
            self.run_id,
        )

    def begin_run(self) -> dict[str, Any]:
        if self._begin_run_result is not None:
            return deepcopy(self._begin_run_result)
        if not self.enabled:
            self._begin_run_result = {
                "enabled": False,
                "quarantined": [],
            }
            return deepcopy(self._begin_run_result)

        stage = simulation_engine_stage_paths(
            self.repo_root,
            self.run_id,
        )
        candidates = (
            (self.raw_path, "current_v2"),
            (self.canonical_path, "current_v2"),
            (stage.raw_dir / "reflection_stories.json", "legacy_v1"),
            (
                stage.canonical_dir
                / f"reflection_stories_simulation_engine_{self.run_id}.json",
                "legacy_v1",
            ),
        )
        existing = [(path, generation) for path, generation in candidates if path.exists()]
        if existing:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            stale_root = stage.raw_dir / "stale"
            destination = stale_root / timestamp
            suffix = 1
            while destination.exists():
                destination = stale_root / f"{timestamp}_{suffix}"
                suffix += 1
            try:
                destination.mkdir(parents=True, exist_ok=False)
                for path, generation in existing:
                    moved = destination / path.name
                    os.replace(path, moved)
                    self._stale_artifacts_quarantined.append(
                        {
                            "original_path": str(path.resolve()),
                            "quarantined_path": str(moved.resolve()),
                            "artifact_generation": generation,
                        }
                    )
            except Exception as exc:
                self._quarantine_failed = True
                self._active_stale_artifact_present = any(
                    path.exists() for path, _generation in candidates
                )
                self._collector_errors.append(
                    {
                        "code": "quarantine_failed",
                        "message": _clean_error(exc),
                    }
                )
        self._begin_run_result = {
            "enabled": True,
            "quarantined": deepcopy(self._stale_artifacts_quarantined),
            "quarantine_failed": self._quarantine_failed,
            "active_stale_artifact_present": (
                self._active_stale_artifact_present
            ),
        }
        return deepcopy(self._begin_run_result)

    def register_agents(self, elements: Any) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "registered_agents": 0}
        self.begin_run()
        candidates = (
            list(elements.values())
            if isinstance(elements, Mapping)
            else list(elements or [])
        )
        for element in candidates:
            if str(getattr(element, "element_type", "")).strip().casefold() != "agent":
                continue
            agent_id = getattr(element, "id", None)
            if (
                agent_id is None
                or isinstance(agent_id, bool)
                or isinstance(agent_id, (Mapping, list, tuple))
                or not str(agent_id).strip()
            ):
                continue
            self._registered_agent_ids.add(_identity_key(agent_id))
        return {
            "enabled": True,
            "registered_agents": len(self._registered_agent_ids),
            "begin_run": deepcopy(self._begin_run_result),
        }

    def _quarantine_active_canonical(self) -> None:
        """Recover an already-written canonical file after readiness fails."""
        if not self.canonical_path.exists():
            return
        stage = simulation_engine_stage_paths(
            self.repo_root,
            self.run_id,
        )
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        stale_root = stage.raw_dir / "stale"
        destination = stale_root / timestamp
        suffix = 1
        while destination.exists():
            destination = stale_root / f"{timestamp}_{suffix}"
            suffix += 1
        try:
            destination.mkdir(parents=True, exist_ok=False)
            moved = destination / self.canonical_path.name
            os.replace(self.canonical_path, moved)
            self._stale_artifacts_quarantined.append(
                {
                    "original_path": str(self.canonical_path.resolve()),
                    "quarantined_path": str(moved.resolve()),
                    "artifact_generation": "current_v2",
                }
            )
        except Exception as exc:
            self._active_stale_artifact_present = self.canonical_path.exists()
            self._collector_errors.append(
                {
                    "code": "canonical_recovery_quarantine_failed",
                    "message": _clean_error(exc),
                }
            )

    def begin_agent_execution(
        self,
        *,
        agent_id: Any,
        decision_point: int,
        tick: int,
        step_id: str,
        action: str = "dock_and_send",
        execution_scope: str = "flat",
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "capture_token": None}
        self.begin_run()
        if action != "dock_and_send":
            return {
                "enabled": True,
                "capture_token": None,
                "reason": "unsupported_action",
            }
        if (
            agent_id is None
            or isinstance(agent_id, bool)
            or isinstance(agent_id, (Mapping, list, tuple))
            or not str(agent_id).strip()
        ):
            raise ValueError("agent_id must be a non-empty JSON scalar")
        for label, value in (
            ("decision_point", decision_point),
            ("tick", tick),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{label} must be an integer")
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be non-empty")
        self._capture_sequence += 1
        token = f"reflection_capture_{self._capture_sequence}"
        self._open_tokens[token] = {
            "capture_sequence": self._capture_sequence,
            "runtime": {
                "agent_id": _json_copy(agent_id),
                "decision_point": decision_point,
                "tick": tick,
                "step_id": step_id.strip(),
                "action": "dock_and_send",
                "execution_scope": str(execution_scope or "flat"),
            },
        }
        return {
            "enabled": True,
            "capture_token": token,
            "capture_sequence": self._capture_sequence,
        }

    def _take_token(
        self,
        execution_token: str,
        *,
        agent_id: Any,
        decision_point: int,
        tick: int,
        step_id: str,
        execution_scope: str,
    ) -> dict[str, Any]:
        token = self._open_tokens.pop(str(execution_token), None)
        if token is None:
            raise ValueError("unknown or already closed reflection execution token")
        runtime = token["runtime"]
        observed = {
            "agent_id": agent_id,
            "decision_point": decision_point,
            "tick": tick,
            "step_id": step_id,
            "execution_scope": str(execution_scope or "flat"),
        }
        expected = {
            key: runtime[key]
            for key in observed
        }
        if any(
            type(observed[key]) is not type(expected[key])
            or observed[key] != expected[key]
            for key in observed
        ):
            self._record_capture_rejection(
                token,
                code="runtime_capture_mismatch",
                path="$.runtime",
                message="recorded runtime coordinates do not match the execution token",
                observed_type="runtime_mismatch",
            )
            raise ValueError("reflection execution token runtime mismatch")
        return token

    def record_agent_execution(
        self,
        *,
        execution_token: str,
        agent_id: Any,
        action_result: Any,
        decision_point: int,
        tick: int,
        step_id: str,
        execution_scope: str = "flat",
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "recorded": False}
        token = self._take_token(
            execution_token,
            agent_id=agent_id,
            decision_point=decision_point,
            tick=tick,
            step_id=step_id,
            execution_scope=execution_scope,
        )
        envelope = (
            action_result.get("reflection_decision")
            if isinstance(action_result, Mapping)
            else None
        )
        raw_context_id: str | None = None
        if isinstance(envelope, Mapping):
            raw_decision = envelope.get("decision")
            if isinstance(raw_decision, Mapping):
                candidate_context_id = raw_decision.get("decision_context_id")
                if isinstance(candidate_context_id, str) and candidate_context_id.strip():
                    raw_context_id = candidate_context_id.strip()
        docking_count, invalid_docking_count = (
            self._capture_docking_protocol_rows(
                action_result,
                runtime={
                    **token["runtime"],
                    "element_id": _json_copy(agent_id),
                },
                decision_context_id=raw_context_id,
            )
        )
        tool_rows: list[dict[str, Any]] = []
        harness_rows: list[dict[str, Any]] = []
        if envelope is None:
            self._missing_envelope_count += 1
            self._record_capture_rejection(
                token,
                code="missing_reflection_decision",
                path="$.action_result.reflection_decision",
                message=(
                    "Agent dock_and_send result did not contain a reflection "
                    "decision envelope"
                ),
                observed_type="missing",
            )
            self._request_incremental_save()
            return {
                "enabled": True,
                "recorded": True,
                "accepted": False,
                "reason": "missing_reflection_decision",
                "docking_protocol_count": docking_count,
                "invalid_docking_protocol_count": invalid_docking_count,
            }
        try:
            validated = self._validate_capture_envelope(
                envelope,
                runtime=token["runtime"],
            )
            context_id = validated["decision"]["decision_context_id"]
            if context_id in self._seen_context_ids:
                self._duplicate_decision_context_count += 1
                raise ReflectionV2ContractError(
                    [
                        {
                            "code": "duplicate_decision_context_id",
                            "path": "$.decision.decision_context_id",
                            "message": (
                                "decision_context_id was already captured in "
                                "this run"
                            ),
                        }
                    ]
                )
            tool_rows = self._reflection_safe_tool_rows(
                action_result,
                envelope=validated,
                runtime=token["runtime"],
            )
            harness_rows = self._reflection_safe_harness_rows(
                action_result,
                envelope=validated,
                runtime=token["runtime"],
            )
            accepted_index = self._accept_envelope(
                validated,
                capture_sequence=token["capture_sequence"],
                tool_rows=tool_rows,
                harness_rows=harness_rows,
            )
        except Exception as exc:
            code = "invalid_reflection_envelope"
            path = "$.action_result.reflection_decision"
            message = _clean_error(exc)
            if isinstance(exc, ReflectionV2ContractError) and exc.errors:
                code = exc.errors[0]["code"]
                path = exc.errors[0]["path"]
                message = exc.errors[0]["message"]
            self._record_capture_rejection(
                token,
                code=code,
                path=path,
                message=message,
                observed_type=type(envelope).__name__,
                observed=envelope,
            )
            self._request_incremental_save()
            return {
                "enabled": True,
                "recorded": True,
                "accepted": False,
                "reason": code,
                "docking_protocol_count": docking_count,
                "invalid_docking_protocol_count": invalid_docking_count,
            }

        self._capture_events.append(
            {
                "capture_sequence": token["capture_sequence"],
                "runtime": token["runtime"],
                "envelope_status": "accepted",
                "accepted_envelope_index": accepted_index,
                "observed_envelope_type": "object",
                "error": None,
                "tool_calls": tool_rows,
                "harness_steps": harness_rows,
            }
        )
        self._request_incremental_save()
        return {
            "enabled": True,
            "recorded": True,
            "accepted": True,
            "capture_sequence": token["capture_sequence"],
            "decision_context_id": validated["decision"][
                "decision_context_id"
            ],
            "docking_protocol_count": docking_count,
            "invalid_docking_protocol_count": invalid_docking_count,
        }

    def record_agent_execution_failure(
        self,
        *,
        execution_token: str,
        agent_id: Any,
        error: Any,
        decision_point: int,
        tick: int,
        step_id: str,
        execution_scope: str = "flat",
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "recorded": False}
        token = self._take_token(
            execution_token,
            agent_id=agent_id,
            decision_point=decision_point,
            tick=tick,
            step_id=step_id,
            execution_scope=execution_scope,
        )
        self._record_capture_rejection(
            token,
            code="action_exception",
            path="$.action",
            message=_clean_error(error),
            observed_type="exception",
        )
        self._request_incremental_save()
        return {
            "enabled": True,
            "recorded": True,
            "accepted": False,
            "reason": "action_exception",
        }

    def _validate_capture_envelope(
        self,
        envelope: Any,
        *,
        runtime: Mapping[str, Any],
    ) -> dict[str, Any]:
        validated = validate_reflection_decision_envelope(envelope)
        if validated["run_id"] != self.run_id:
            raise ReflectionV2ContractError(
                [
                    {
                        "code": "run_id_mismatch",
                        "path": "$.run_id",
                        "message": "envelope run_id does not match the collector",
                    }
                ]
            )
        checks = (
            (
                "$.agent.agent_id",
                validated["agent"]["agent_id"],
                runtime["agent_id"],
                "agent_id_mismatch",
            ),
            (
                "$.decision.decision_point",
                validated["decision"]["decision_point"],
                runtime["decision_point"],
                "decision_point_mismatch",
            ),
            (
                "$.decision.tick",
                validated["decision"]["tick"],
                runtime["tick"],
                "tick_mismatch",
            ),
        )
        for path, observed, expected, code in checks:
            if type(observed) is not type(expected) or observed != expected:
                raise ReflectionV2ContractError(
                    [
                        {
                            "code": code,
                            "path": path,
                            "message": "envelope identity does not match runtime capture",
                        }
                    ]
                )
        return validated

    def _accept_envelope(
        self,
        envelope: Mapping[str, Any],
        *,
        capture_sequence: int,
        tool_rows: list[dict[str, Any]],
        harness_rows: list[dict[str, Any]],
    ) -> int:
        detached = _json_copy(envelope)
        context_id = detached["decision"]["decision_context_id"]
        self._seen_context_ids.add(context_id)
        # tool_rows / harness_rows are detached, sanitized lists built by
        # _reflection_safe_*_rows. The accepted entry and its capture event
        # share them instead of each holding a copy; nothing mutates them
        # after this point and every export path copies or serializes.
        self._accepted.append(
            {
                "capture_sequence": capture_sequence,
                "envelope": detached,
                "tool_rows": tool_rows,
                "harness_rows": harness_rows,
            }
        )
        return len(self._accepted) - 1

    def _record_capture_rejection(
        self,
        token: Mapping[str, Any],
        *,
        code: str,
        path: str,
        message: str,
        observed_type: str,
        observed: Any = None,
    ) -> None:
        self._rejected_envelope_count += 1
        if self._rejected_envelope_count > _MAX_REJECTION_DETAILS:
            return
        event: dict[str, Any] = {
            "capture_sequence": token["capture_sequence"],
            "runtime": token["runtime"],
            "envelope_status": "rejected",
            "accepted_envelope_index": None,
            "observed_envelope_type": observed_type,
            "error": {
                "code": str(code)[:120],
                "path": str(path)[:240],
                "message": _clean_error(message),
            },
            "tool_calls": [],
            "harness_steps": [],
        }
        if observed is not None:
            try:
                event["observed_envelope_sha256"] = canonical_json_sha256(
                    observed
                )
            except Exception:
                pass
        self._capture_events.append(event)

    def _reflection_safe_tool_rows(
        self,
        action_result: Any,
        *,
        envelope: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        if not self.include_simulation_context or not isinstance(
            action_result,
            Mapping,
        ):
            return []
        raw_rows = action_result.get("results", [])
        if not isinstance(raw_rows, list):
            return []
        context_id = envelope["decision"]["decision_context_id"]
        agent_id = envelope["agent"]["agent_id"]
        rows: list[dict[str, Any]] = []
        for ordinal, raw in enumerate(raw_rows, start=1):
            if not isinstance(raw, Mapping):
                continue
            payload = raw.get("payload")
            payload = payload if isinstance(payload, Mapping) else {}
            content = payload.get("content", [])
            if content is None:
                content = []
            if not isinstance(content, list):
                content = [content]
            receiver_id = _redact_safe_value(payload.get("receiver_id"))
            receiver_digest = canonical_json_sha256(receiver_id)[:12]
            tool_id = _redact_safe_value(raw.get("tool_id", ordinal))
            rows.append(
                {
                    "agent_id": agent_id,
                    "decision_context_id": context_id,
                    "decision_point": runtime["decision_point"],
                    "tick": runtime["tick"],
                    "active_step": runtime["tick"],
                    "step_id": runtime["step_id"],
                    "tool_call_id": (
                        f"{context_id}::tool={tool_id}::result={ordinal}"
                        f"::receiver={receiver_digest}"
                    ),
                    "tool_id": tool_id,
                    "result_ordinal": ordinal,
                    "allowed": bool(raw.get("allowed", False)),
                    "reason": _clean_error(raw.get("reason", ""), 512),
                    "receiver_id": receiver_id,
                    "element_type": (
                        None
                        if payload.get("element_type") is None
                        else _clean_error(payload.get("element_type"), 240)
                    ),
                    "narrative": (
                        None
                        if payload.get("narrative") is None
                        else _clean_error(payload.get("narrative"), 512)
                    ),
                    "content": _redact_safe_value(content),
                }
            )
        return _json_copy(rows)

    @staticmethod
    def _validated_docking_payload(
        value: Any,
        *,
        sender_id: Any,
    ) -> dict[str, Any]:
        """Return one exact serialized DockingProtocol payload."""

        if not isinstance(value, Mapping):
            raise TypeError("payload must be an object")
        required_fields = {
            "sender_id",
            "receiver_id",
            "element_type",
            "content",
            "narrative",
        }
        observed_fields = set(value)
        if observed_fields != required_fields:
            raise ValueError(
                "payload fields must exactly match DockingProtocol"
            )
        for field_name in ("sender_id", "receiver_id"):
            identity = value.get(field_name)
            if (
                identity is None
                or isinstance(identity, bool)
                or isinstance(identity, (Mapping, list, tuple))
                or (isinstance(identity, str) and not identity.strip())
            ):
                raise ValueError(f"payload.{field_name} must be a JSON identity")
        if _identity_key(value.get("sender_id")) != _identity_key(sender_id):
            raise ValueError("payload.sender_id does not match the executing element")
        if not isinstance(value.get("element_type"), str):
            raise TypeError("payload.element_type must be text")
        if not isinstance(value.get("content"), list):
            raise TypeError("payload.content must be an array")
        if not isinstance(value.get("narrative"), str):
            raise TypeError("payload.narrative must be text")
        return _json_copy(dict(value))

    @staticmethod
    def _docking_memory_event_id(
        raw: Mapping[str, Any],
        *,
        receiver: bool,
    ) -> str | None:
        if receiver:
            docking_result = raw.get("docking_result")
            if not isinstance(docking_result, Mapping):
                return None
            landing_result = docking_result.get("landing_result")
            if not isinstance(landing_result, Mapping):
                return None
            memory_event = landing_result.get("memory_event")
            if not isinstance(memory_event, Mapping):
                return None
            value = memory_event.get("memory_event_id")
        else:
            delivery = raw.get("memory_delivery")
            if not isinstance(delivery, Mapping):
                return None
            value = delivery.get("memory_event_id")
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _capture_docking_protocol_rows(
        self,
        action_result: Any,
        *,
        runtime: Mapping[str, Any],
        decision_context_id: str | None,
    ) -> tuple[int, int]:
        """Capture valid raw docking attempts independently of envelope status."""

        if not self.include_simulation_context or not isinstance(
            action_result,
            Mapping,
        ):
            return 0, 0
        raw_rows = action_result.get("results", [])
        if not isinstance(raw_rows, list):
            return 0, 0

        self._docking_capture_sequence += 1
        capture_sequence = self._docking_capture_sequence
        captured = 0
        rejected = 0
        for ordinal, raw in enumerate(raw_rows, start=1):
            if not isinstance(raw, Mapping) or raw.get("payload") is None:
                continue
            try:
                payload = self._validated_docking_payload(
                    raw.get("payload"),
                    sender_id=runtime["element_id"],
                )
            except Exception as exc:
                rejected += 1
                if len(self._collector_errors) < _MAX_REJECTION_DETAILS:
                    self._collector_errors.append(
                        {
                            "code": "invalid_docking_protocol_payload",
                            "message": _clean_error(
                                f"result {ordinal}: {exc}"
                            ),
                        }
                    )
                continue

            docking_result = raw.get("docking_result")
            landed = bool(
                isinstance(docking_result, Mapping)
                and docking_result.get("success") is True
            )
            row = {
                "docking_id": (
                    f"{self.run_id}::docking::{capture_sequence}"
                    f"::result::{ordinal}"
                ),
                "capture_sequence": capture_sequence,
                "result_ordinal": ordinal,
                "decision_point": runtime["decision_point"],
                "tick": runtime["tick"],
                "step_id": runtime["step_id"],
                "execution_scope": runtime["execution_scope"],
                "decision_context_id": decision_context_id,
                "delivery_status": "landed" if landed else "rejected",
                "sender_memory_event_id": self._docking_memory_event_id(
                    raw,
                    receiver=False,
                ),
                "receiver_memory_event_id": self._docking_memory_event_id(
                    raw,
                    receiver=True,
                ),
                "payload": payload,
            }
            self._docking_rows.append(row)
            captured += 1
        return captured, rejected

    def record_docking_execution(
        self,
        *,
        element_id: Any,
        action_result: Any,
        decision_point: int,
        tick: int,
        step_id: str,
        execution_scope: str = "flat",
    ) -> dict[str, Any]:
        """Capture non-Agent docking attempts, including Generator sends."""

        if not self.enabled:
            return {"enabled": False, "recorded": False}
        if (
            element_id is None
            or isinstance(element_id, bool)
            or isinstance(element_id, (Mapping, list, tuple))
            or not str(element_id).strip()
        ):
            raise ValueError("element_id must be a non-empty JSON scalar")
        for label, value in (
            ("decision_point", decision_point),
            ("tick", tick),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{label} must be an integer")
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be non-empty")
        runtime = {
            "element_id": _json_copy(element_id),
            "decision_point": decision_point,
            "tick": tick,
            "step_id": step_id.strip(),
            "execution_scope": str(execution_scope or "flat"),
        }
        captured, rejected = self._capture_docking_protocol_rows(
            action_result,
            runtime=runtime,
            decision_context_id=None,
        )
        self._request_incremental_save()
        return {
            "enabled": True,
            "recorded": bool(captured or rejected),
            "docking_protocol_count": captured,
            "invalid_docking_protocol_count": rejected,
        }

    def _reflection_safe_harness_rows(
        self,
        action_result: Any,
        *,
        envelope: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Project sanitized sub-agent structured I/O into Reflection context."""

        if not self.include_simulation_context or not isinstance(
            action_result,
            Mapping,
        ):
            return []
        pipeline = action_result.get("generation_pipeline")
        if pipeline is None:
            return []
        if not isinstance(pipeline, Mapping):
            raise TypeError("generation_pipeline must be an object")
        raw_rows = pipeline.get("harness_trace", [])
        if raw_rows is None:
            return []
        if not isinstance(raw_rows, list):
            raise TypeError("generation_pipeline.harness_trace must be an array")

        context_id = envelope["decision"]["decision_context_id"]
        agent_id = envelope["agent"]["agent_id"]
        known_task_ids = {
            str(task["task_id"])
            for task in envelope["decision"]["tasks"]
        }
        rows: list[dict[str, Any]] = []
        seen_sequences: set[int] = set()
        for index, raw in enumerate(raw_rows):
            if not isinstance(raw, Mapping):
                raise TypeError(f"harness_trace[{index}] must be an object")
            sequence = raw.get("sequence")
            if (
                isinstance(sequence, bool)
                or not isinstance(sequence, int)
                or sequence < 1
            ):
                raise ValueError(f"harness_trace[{index}].sequence is invalid")
            if sequence in seen_sequences:
                raise ValueError("Harness trace sequences must be unique")
            seen_sequences.add(sequence)
            trace_id = str(raw.get("trace_id") or "").strip()
            expected_trace_id = f"{context_id}::harness::{sequence}"
            if trace_id != expected_trace_id:
                raise ValueError("Harness trace identity does not match its decision")
            task_ids = raw.get("task_ids")
            if not isinstance(task_ids, list) or not task_ids:
                raise TypeError("Harness task_ids must be a non-empty array")
            normalized_task_ids = [str(task_id).strip() for task_id in task_ids]
            if (
                any(not task_id for task_id in normalized_task_ids)
                or len(normalized_task_ids) != len(set(normalized_task_ids))
                or not set(normalized_task_ids).issubset(known_task_ids)
            ):
                raise ValueError("Harness task_ids do not match the decision tasks")
            role = str(raw.get("role") or "").strip()
            subagent_name = str(raw.get("subagent_name") or "").strip()
            status = str(raw.get("status") or "").strip()
            if not role or not subagent_name:
                raise ValueError("Harness role and subagent_name must be non-empty")
            if status not in {"completed", "failed"}:
                raise ValueError("Harness status must be completed or failed")
            input_payload = raw.get("input")
            output_payload = raw.get("output")
            if not isinstance(input_payload, Mapping) or not isinstance(
                output_payload,
                Mapping,
            ):
                raise TypeError("Harness input and output must be objects")
            provider = raw.get("provider")
            model = raw.get("model")
            rows.append(
                {
                    "agent_id": _json_copy(agent_id),
                    "decision_context_id": context_id,
                    "decision_point": runtime["decision_point"],
                    "tick": runtime["tick"],
                    "step_id": runtime["step_id"],
                    "trace_id": trace_id,
                    "sequence": sequence,
                    "subagent_name": subagent_name,
                    "role": role,
                    "provider": (
                        None if provider is None else _clean_error(provider, 120)
                    ),
                    "model": None if model is None else _clean_error(model, 240),
                    "status": status,
                    "task_ids": normalized_task_ids,
                    "input": _redact_safe_value(input_payload),
                    "output": _redact_safe_value(output_payload),
                }
            )
        return _json_copy(rows)

    def _context_tables(self) -> dict[str, list[dict[str, Any]]]:
        return _json_copy(self._context_tables_view())

    def _context_tables_view(self) -> dict[str, list[dict[str, Any]]]:
        """Context tables as lists of references to collector-owned rows.

        Private: for synchronous validation, counting and writing. Same rows and order as
        _context_tables(), without copying them.
        """
        tables: dict[str, list[dict[str, Any]]] = {
            "grid_state_table": [],
            "agent_placement_table": [],
            "simulation_tool_call_table": [],
            "docking_protocol_table": [],
            "group_action_table": [],
            "harness_trace_table": [],
        }
        if not self.include_simulation_context:
            return tables
        for accepted in self._accepted:
            context_rows = accepted["envelope"]["context_rows"]
            tables["grid_state_table"].extend(context_rows["grid_state_table"])
            tables["agent_placement_table"].extend(
                context_rows["agent_placement_table"]
            )
            tables["simulation_tool_call_table"].extend(accepted["tool_rows"])
            tables["harness_trace_table"].extend(accepted.get("harness_rows", []))
        tables["docking_protocol_table"].extend(self._docking_rows)
        return tables

    def _build_candidate_payload_view(self) -> dict[str, Any] | None:
        if not self._accepted:
            return None
        agents: dict[tuple[str, str], dict[str, Any]] = {}
        decisions: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
        for accepted in self._accepted:
            envelope = accepted["envelope"]
            agent = envelope["agent"]
            key = _identity_key(agent["agent_id"])
            record = agents.setdefault(
                key,
                {
                    **agent,
                    "decisions": [],
                },
            )
            if any(
                record[field] != agent[field]
                for field in (
                    "agent_type",
                    "profile_fingerprint",
                    "pathway_package_fingerprint",
                )
            ):
                raise ValueError("conflicting Agent metadata across envelopes")
            decisions.setdefault(key, []).append(
                (
                    accepted["capture_sequence"],
                    _project_envelope_decision_view(
                        envelope["decision"]
                    ),
                )
            )
        payload_agents: list[dict[str, Any]] = []
        for key in sorted(agents):
            record = agents[key]
            ordered = sorted(
                decisions[key],
                key=lambda item: (
                    item[1]["decision_point"],
                    item[1]["tick"],
                    item[0],
                    item[1]["decision_context_id"],
                ),
            )
            record["decisions"] = [decision for _sequence, decision in ordered]
            payload_agents.append(record)
        return {
            "schema_version": REFLECTION_INPUT_SCHEMA_VERSION,
            "run_id": self.run_id,
            "contract_revision": self.contract_revision,
            "producer": {
                "system": "simulation_engine",
                "schema_version": REFLECTION_COLLECTOR_SCHEMA_VERSION,
            },
            "simulation_context": self._context_tables_view(),
            "agents": payload_agents,
        }

    def _close_unfinished_execution_tokens(self) -> None:
        for _token_id, token in sorted(
            self._open_tokens.items(),
            key=lambda item: item[1]["capture_sequence"],
        ):
            self._missing_envelope_count += 1
            self._record_capture_rejection(
                token,
                code="action_result_missing",
                path="$.action_result",
                message="Expected Agent execution did not return an action result",
                observed_type="missing",
            )
        self._open_tokens.clear()

    def _metrics(self) -> dict[str, int]:
        decisions = [
            accepted["envelope"]["decision"]
            for accepted in self._accepted
        ]
        tasks = [
            task
            for decision in decisions
            for task in decision["tasks"]
        ]
        return {
            "decision_context_count": len(decisions),
            "task_count": len(tasks),
            "completed_task_count": sum(
                task["status"] == "completed" for task in tasks
            ),
            "failed_task_count": sum(
                task["status"] == "failed" for task in tasks
            ),
            "empty_evidence_chain_count": sum(
                task["status"] == "completed"
                and not task["responder"]["evidence_chain"]
                for task in tasks
            ),
        }

    def _primary_withheld_reason(self, status: str) -> str:
        if status != "success":
            return "simulation_not_successful"
        if not self._manifest_verified:
            return "manifest_verification_failed"
        if self._quarantine_failed:
            return "quarantine_failed"
        if self._raw_write_failed:
            return "raw_write_failed"
        if not self._accepted:
            return "no_reflection_decisions"
        if self._open_tokens:
            return "unfinished_expected_execution"
        if any(
            accepted["envelope"]["contract_revision"]
            != self.contract_revision
            for accepted in self._accepted
        ):
            return "contract_revision_mismatch"
        if self._duplicate_decision_context_count:
            return "duplicate_decision_context"
        if self._rejected_envelope_count:
            return "invalid_reflection_envelope"
        if self._candidate_error:
            return "invalid_assembled_payload"
        if self._canonical_write_failed:
            return "canonical_write_failed"
        return ""

    def _readiness(self, metrics: dict[str, int] | None = None) -> dict[str, Any]:
        if metrics is None:
            metrics = self._metrics()
        return {
            "canonical_ready": self._canonical_ready,
            "canonical_withheld_reason": self._canonical_withheld_reason,
            "capture_attempt_count": self._capture_sequence,
            "accepted_envelope_count": len(self._accepted),
            "rejected_envelope_count": self._rejected_envelope_count,
            "missing_envelope_count": self._missing_envelope_count,
            "duplicate_decision_context_count": (
                self._duplicate_decision_context_count
            ),
            "decision_context_count": metrics["decision_context_count"],
            "task_count": metrics["task_count"],
            "completed_task_count": metrics["completed_task_count"],
            "failed_task_count": metrics["failed_task_count"],
        }

    def build_capture_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": REFLECTION_CAPTURE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "contract_revision": self.contract_revision,
            "collector": {
                "schema_version": REFLECTION_COLLECTOR_SCHEMA_VERSION,
                "started_at": self.started_at,
                "finalized_at": self.finalized_at,
                "finalized_status": self.finalized_status,
            },
            "readiness": self._readiness(),
            "capture_events": _json_copy(self._capture_events),
            "accepted_envelopes": [
                _json_copy(item["envelope"]) for item in self._accepted
            ],
            "candidate_reflection_payload": _json_copy(
                self._candidate_payload
            ),
            "context_tables": self._context_tables(),
            "stale_artifacts_quarantined": _json_copy(
                self._stale_artifacts_quarantined
            ),
            "collector_errors": _json_copy(self._collector_errors),
        }
        if self._manifest_verified:
            return validate_reflection_capture_payload(payload)
        return payload

    def _capture_payload_view(self, metrics: dict[str, int] | None = None) -> dict[str, Any]:
        """Raw-capture payload built from references to collector state.

        Private and short-lived: the caller must serialize it before the
        collector changes again and must not modify it. Collector state is
        plain JSON data (every stored value went through _json_copy or a
        validator), so writing this view gives the same bytes as writing
        build_capture_payload(), without a detached copy of the whole history.
        """
        return {
            "schema_version": REFLECTION_CAPTURE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "contract_revision": self.contract_revision,
            "collector": {
                "schema_version": REFLECTION_COLLECTOR_SCHEMA_VERSION,
                "started_at": self.started_at,
                "finalized_at": self.finalized_at,
                "finalized_status": self.finalized_status,
            },
            "readiness": self._readiness(metrics),
            "capture_events": self._capture_events,
            "accepted_envelopes": [item["envelope"] for item in self._accepted],
            "candidate_reflection_payload": self._candidate_payload,
            "context_tables": self._context_tables_view(),
            "stale_artifacts_quarantined": self._stale_artifacts_quarantined,
            "collector_errors": self._collector_errors,
        }

    def _write_raw_capture(
        self, metrics: dict[str, int] | None = None,
    ) -> tuple[str, int] | None:
        """Validate and atomically write the raw capture from the private view."""
        payload = self._capture_payload_view(metrics)
        if self._manifest_verified:
            check_reflection_capture_schema(payload)
        if metrics is None:  # Incremental saves do not issue a final receipt.
            _atomic_write_json(self.raw_path, payload, fingerprint=False)
            return None
        result = _atomic_write_json(self.raw_path, payload)
        return result if self._manifest_verified else None

    def _incremental_write_allowed(self) -> bool:
        return bool(
            self.enabled
            and self.write_incremental
            and not self._quarantine_failed
        )

    def _request_incremental_save(self) -> dict[str, Any] | None:
        """Ask for a raw export after a record changed collector state.

        Outside a batch this writes at once. Inside a batch it only marks the
        batch dirty; the outermost batch writes once when it closes.
        """
        if self._incremental_batch_depth:
            if self._incremental_write_allowed():
                self._incremental_batch_dirty = True
            return None
        return self.save_incremental()

    @contextmanager
    def batch_incremental_writes(self) -> Iterator[None]:
        """Coalesce record-triggered raw exports into one write.

        Used at the structure join, where every buffered capture would
        otherwise rewrite the whole raw file. Records are still counted,
        sequenced and validated one at a time; only the export is deferred.
        The outermost batch writes once if any record asked for a write, also
        when an ordinary exception interrupts it (best-effort diagnostic of
        the records applied so far). A BaseException that is not an Exception
        (pause, termination) skips the write: the run resumes from its
        checkpoint and replays the section. Explicit save_incremental() calls
        are never deferred.
        """
        self._incremental_batch_depth += 1
        write = True
        try:
            yield
        except Exception:
            raise
        except BaseException:
            write = False
            raise
        finally:
            self._incremental_batch_depth -= 1
            if self._incremental_batch_depth == 0:
                dirty = self._incremental_batch_dirty
                self._incremental_batch_dirty = False
                if dirty and write:
                    self.save_incremental()

    def save_incremental(self) -> dict[str, Any]:
        if not self.enabled or not self.write_incremental:
            return {"saved": False, "reason": "incremental_disabled"}
        if self._quarantine_failed:
            return {"saved": False, "reason": "quarantine_failed"}
        try:
            ensure_run_layout(self.repo_root, self.run_id)
            self._write_raw_capture()
            self._saved_raw = True
            return {"saved": True, "path": str(self.raw_path.resolve())}
        except Exception as exc:
            self._raw_write_failed = True
            self._collector_errors.append(
                {
                    "code": "raw_write_failed",
                    "message": _clean_error(exc),
                }
            )
            return {"saved": False, "reason": "raw_write_failed"}

    def export_continuation_state(self, *, streaming: bool = False) -> dict[str, Any]:
        """Typed continuation export of complete Reflection ingestion state.

        Includes registered agents, sequences, docking rows, captured records,
        seen-context dedupe and open invocation tokens (plain data, never
        pointers into in-memory structures). Filesystem write-result flags are
        restored so finalized artifact state is not fabricated on resume.
        """
        from simulation_engine.continuation.chunks import json_copy_view
        copy_value = (lambda value, **kwargs: json_copy_view(value, generator=False)) if streaming else _json_copy
        return {
            "schema_version": "simulation_reflection_collector_continuation.v1",
            "run_id": self.run_id,
            "enabled": bool(self.enabled),
            "registered_agent_ids": [
                [kind, value] for kind, value in sorted(self._registered_agent_ids)
            ],
            "capture_sequence": int(self._capture_sequence),
            "docking_capture_sequence": int(self._docking_capture_sequence),
            "docking_rows": copy_value(self._docking_rows),
            "open_tokens": copy_value(self._open_tokens),
            "capture_events": copy_value(self._capture_events),
            "accepted": copy_value(self._accepted),
            "seen_context_ids": sorted(self._seen_context_ids),
            "rejected_envelope_count": int(self._rejected_envelope_count),
            "missing_envelope_count": int(self._missing_envelope_count),
            "duplicate_decision_context_count": int(self._duplicate_decision_context_count),
            "collector_errors": copy_value(self._collector_errors),
        }

    def import_continuation_state(self, state: dict[str, Any]) -> None:
        """Install committed Reflection state into a fresh collector."""
        self._install_continuation_state(state, _json_copy)

    def import_owned_continuation_state(self, state: dict[str, Any]) -> None:
        """Consume private decoded JSON collections without another history tree."""
        self._install_continuation_state(state, _owned_json)

    def _install_continuation_state(self, state, copy_value):
        if not isinstance(state, dict) or state.get("schema_version") != "simulation_reflection_collector_continuation.v1":
            raise ValueError("Unsupported Reflection collector continuation schema")
        if str(state.get("run_id") or "") != self.run_id:
            raise ValueError("Reflection collector continuation run identity mismatch")
        self._registered_agent_ids = {
            (str(kind), value) for kind, value in state.get("registered_agent_ids", [])
        }
        self._capture_sequence = int(state.get("capture_sequence", 0))
        self._docking_capture_sequence = int(state.get("docking_capture_sequence", 0))
        self._docking_rows = copy_value(state.get("docking_rows", []))
        self._open_tokens = copy_value(state.get("open_tokens", {}))
        self._capture_events = copy_value(state.get("capture_events", []))
        self._accepted = copy_value(state.get("accepted", []))
        self._share_restored_trace_rows()
        self._seen_context_ids = {
            str(context_id) for context_id in state.get("seen_context_ids", [])
        }
        self._rejected_envelope_count = int(state.get("rejected_envelope_count", 0))
        self._missing_envelope_count = int(state.get("missing_envelope_count", 0))
        self._duplicate_decision_context_count = int(
            state.get("duplicate_decision_context_count", 0)
        )
        self._collector_errors = copy_value(state.get("collector_errors", []))

    def _share_restored_trace_rows(self) -> None:
        """Let restored accepted entries and their events share trace rows.

        A checkpoint stores the rows twice (event and accepted entry), so a
        restore decodes two copies. Where an accepted event and its entry
        (matched by accepted index and capture sequence) hold equal rows,
        keep one; rows that differ stay distinct as recorded.
        """
        for event in self._capture_events:
            if not isinstance(event, dict) or event.get("envelope_status") != "accepted":
                continue
            index = event.get("accepted_envelope_index")
            if isinstance(index, bool) or not isinstance(index, int):
                continue
            if not 0 <= index < len(self._accepted):
                continue
            accepted = self._accepted[index]
            if not isinstance(accepted, dict) or accepted.get(
                "capture_sequence"
            ) != event.get("capture_sequence"):
                continue
            for event_key, accepted_key in (
                ("tool_calls", "tool_rows"),
                ("harness_steps", "harness_rows"),
            ):
                rows = accepted.get(accepted_key)
                if isinstance(rows, list) and event.get(event_key) == rows:
                    event[event_key] = rows

    def finalize(self, status: str) -> dict[str, Any]:
        if not self.enabled:
            return {
                "enabled": False,
                "raw_sha256": None, "raw_bytes": None,
                "canonical_sha256": None, "canonical_bytes": None,
                "saved_raw": False,
                "saved_canonical": False,
                "finalized_status": str(status),
                "canonical_ready": False,
                "canonical_withheld_reason": "",
                "contract_revision": self.contract_revision,
                "capture_attempt_count": 0,
                "accepted_envelope_count": 0,
                "rejected_envelope_count": 0,
                "missing_envelope_count": 0,
                "duplicate_decision_context_count": 0,
                "agent_count": 0,
                "decision_context_count": 0,
                "task_count": 0,
                "completed_task_count": 0,
                "failed_task_count": 0,
                "empty_evidence_chain_count": 0,
                "context_row_counts": {
                    "grid_state_table": 0,
                    "agent_placement_table": 0,
                    "simulation_tool_call_table": 0,
                    "docking_protocol_table": 0,
                    "group_action_table": 0,
                    "harness_trace_table": 0,
                },
                "stale_artifacts_quarantined": [],
                "raw_path": str(self.raw_path.resolve()),
                "canonical_path": None,
            }
        self.begin_run()
        self.finalized_status = str(status)
        self.finalized_at = _utc_now()
        unfinished_before_close = bool(self._open_tokens)
        self._close_unfinished_execution_tokens()
        try:
            self._candidate_payload = self._build_candidate_payload_view()
            if self._candidate_payload is not None:
                check_reflection_signals_payload(
                    self._candidate_payload
                )
        except Exception as exc:
            self._candidate_error = _clean_error(exc)
            self._collector_errors.append(
                {
                    "code": "invalid_assembled_payload",
                    "message": self._candidate_error,
                }
            )

        if unfinished_before_close:
            self._canonical_withheld_reason = "unfinished_expected_execution"
        else:
            self._canonical_withheld_reason = self._primary_withheld_reason(
                self.finalized_status
            )
        raw_digest = canonical_digest = None
        metrics = self._metrics()
        eligible = not self._canonical_withheld_reason

        if not self._quarantine_failed:
            try:
                ensure_run_layout(self.repo_root, self.run_id)
                self._write_raw_capture(metrics)
                self._saved_raw = True
            except Exception as exc:
                self._raw_write_failed = True
                self._saved_raw = False
                self._canonical_withheld_reason = "raw_write_failed"
                self._collector_errors.append(
                    {
                        "code": "raw_write_failed",
                        "message": _clean_error(exc),
                    }
                )
        eligible = eligible and self._saved_raw and not self._raw_write_failed

        if eligible and self._candidate_payload is not None:
            try:
                canonical_digest = _atomic_write_json(
                    self.canonical_path,
                    self._candidate_payload,
                )
                self._saved_canonical = True
                self._canonical_ready = True
                self._canonical_withheld_reason = ""
            except Exception as exc:
                self._canonical_write_failed = True
                self._canonical_ready = False
                self._saved_canonical = False
                self._canonical_withheld_reason = "canonical_write_failed"
                self._collector_errors.append(
                    {
                        "code": "canonical_write_failed",
                        "message": _clean_error(exc),
                    }
                )
        else:
            self._saved_canonical = False
            self._canonical_ready = False

        # Persist post-write readiness in the diagnostic artifact.
        if self._saved_raw and not self._quarantine_failed:
            try:
                raw_digest = self._write_raw_capture(metrics)
            except Exception as exc:
                self._raw_write_failed = True
                self._saved_raw = False
                self._canonical_ready = False
                self._saved_canonical = False
                self._canonical_withheld_reason = "raw_write_failed"
                self._collector_errors.append(
                    {
                        "code": "raw_postwrite_update_failed",
                        "message": _clean_error(exc),
                    }
                )
                canonical_digest = None
                self._quarantine_active_canonical()
                # Make one best-effort write of the now-withheld final state.
                try:
                    raw_digest = self._write_raw_capture(metrics)
                    self._saved_raw = True
                except Exception as retry_exc:
                    self._collector_errors.append(
                        {
                            "code": "raw_final_state_write_failed",
                            "message": _clean_error(retry_exc),
                        }
                    )

        tables = (self._candidate_payload["simulation_context"]
                  if self._candidate_payload is not None else self._context_tables_view())
        agent_count = (
            len(self._candidate_payload.get("agents", []))
            if isinstance(self._candidate_payload, Mapping)
            else len(
                {
                    _identity_key(item["envelope"]["agent"]["agent_id"])
                    for item in self._accepted
                }
            )
        )
        return {
            "enabled": True,
            "raw_sha256": raw_digest[0] if raw_digest else None,
            "raw_bytes": raw_digest[1] if raw_digest else None,
            "canonical_sha256": canonical_digest[0] if canonical_digest else None,
            "canonical_bytes": canonical_digest[1] if canonical_digest else None,
            "saved_raw": self._saved_raw,
            "saved_canonical": self._saved_canonical,
            "finalized_status": self.finalized_status,
            "canonical_ready": self._canonical_ready,
            "canonical_withheld_reason": self._canonical_withheld_reason,
            "contract_revision": self.contract_revision,
            "capture_attempt_count": self._capture_sequence,
            "accepted_envelope_count": len(self._accepted),
            "rejected_envelope_count": self._rejected_envelope_count,
            "missing_envelope_count": self._missing_envelope_count,
            "duplicate_decision_context_count": (
                self._duplicate_decision_context_count
            ),
            "agent_count": agent_count,
            "decision_context_count": metrics["decision_context_count"],
            "task_count": metrics["task_count"],
            "completed_task_count": metrics["completed_task_count"],
            "failed_task_count": metrics["failed_task_count"],
            "empty_evidence_chain_count": metrics[
                "empty_evidence_chain_count"
            ],
            "context_row_counts": {
                key: len(value) for key, value in tables.items()
            },
            "stale_artifacts_quarantined": _json_copy(
                self._stale_artifacts_quarantined
            ),
            "raw_path": str(self.raw_path.resolve()),
            "canonical_path": (
                str(self.canonical_path.resolve())
                if self._saved_canonical
                else None
            ),
        }


__all__ = ["ReflectionIngestionCollector"]
