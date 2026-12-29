from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    build_comparability_index,
    extract_reflection_payload,
)
from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    normalize_reflection_signals_v2,
)
from reflection_engine.Reflection_engine_main.reflection_source_status import (
    classify_reflection_source_statuses,
)



@dataclass(frozen=True)
class ParsedReflectionUpload:
    file_name: str
    file_hash: str
    source_uploaded_json: dict[str, Any]
    uploaded_json: dict[str, Any]
    source_json_sha256: str
    execution_json_sha256: str
    comparability_index: dict[str, Any]
    source_schema_version: str
    schema_version: str
    agent_count: int
    decision_context_count: int
    answer_count: int
    tick_count: int
    memory_count: int
    memory_agent_count: int
    source_status_counts: dict[str, int]
    source_warnings: tuple[str, ...]



def make_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ReflectionUploadError(ValueError):
    """A safe upload failure with a user message and log-only detail."""

    def __init__(
        self,
        *,
        stage: str,
        user_message: str,
        technical_detail: str,
    ) -> None:
        super().__init__(user_message)
        self.stage = stage
        self.user_message = user_message
        self.technical_detail = technical_detail


def _upload_error(
    *, stage: str, user_message: str, error: Exception
) -> ReflectionUploadError:
    return ReflectionUploadError(
        stage=stage,
        user_message=user_message,
        technical_detail=f"{type(error).__name__}: {error}",
    )


def _capture_warnings(
    source_uploaded_json: dict[str, Any], source_schema_version: str
) -> tuple[str, ...]:
    if source_schema_version != "simulation_reflection_capture.v2":
        return ()
    readiness = source_uploaded_json.get("readiness")
    if not isinstance(readiness, dict) or readiness.get("canonical_ready") is not False:
        return ()
    return (
        "Simulation marked its canonical export as not ready. The embedded "
        "reflection candidate passed validation, so Reflection is using that "
        "candidate while preserving the source capture for audit.",
    )


def parse_reflection_upload(file_bytes: bytes, file_name: str) -> ParsedReflectionUpload:
    try:
        source_uploaded_json = json.loads(file_bytes.decode("utf-8"))
    except Exception as exc:
        raise _upload_error(
            stage="json_decoding",
            user_message=(
                "This file is not valid UTF-8 JSON. Export it again or choose "
                "the Simulation reflection JSON file."
            ),
            error=exc,
        ) from exc

    try:
        uploaded_json, source_schema_version = extract_reflection_payload(
            source_uploaded_json
        )
    except Exception as exc:
        raise _upload_error(
            stage="capture_extraction",
            user_message=(
                "This is not a supported Simulation reflection export. Upload "
                "reflection_signals.v2, or a diagnostic capture containing an "
                "embedded v2 candidate."
            ),
            error=exc,
        ) from exc

    try:
        context = normalize_reflection_signals_v2(uploaded_json)
    except Exception as exc:
        raise _upload_error(
            stage="contract_normalization",
            user_message=(
                "The embedded reflection data does not satisfy the Reflection "
                "contract. Use the Simulation reflection export or run the "
                "capture recovery utility."
            ),
            error=exc,
        ) from exc

    try:
        comparability_index = build_comparability_index(source_uploaded_json)
    except Exception as exc:
        raise _upload_error(
            stage="comparability_indexing",
            user_message=(
                "The reflection data is valid, but its completed tasks could not "
                "be grouped for comparison. Confirm that task provenance and "
                "routed action-space fields are present."
            ),
            error=exc,
        ) from exc

    tasks = context.answer_units

    agent_ids = {task.agent_id for task in tasks}
    ticks = {task.tick for task in tasks}
    memory_count = 0
    memory_agent_ids: set[Any] = set()
    for raw_agent in uploaded_json.get("agents", []):
        if not isinstance(raw_agent, dict):
            continue
        agent_memory_count = 0
        for decision in raw_agent.get("decisions", []):
            if not isinstance(decision, dict):
                continue
            events = decision.get("memory_events")
            if isinstance(events, list):
                agent_memory_count += len(events)
            elif isinstance(events, dict):
                for key in ("items", "records", "events"):
                    rows = events.get(key)
                    if isinstance(rows, list):
                        agent_memory_count += len(rows)
                        break
        memory_count += agent_memory_count
        if agent_memory_count:
            memory_agent_ids.add(raw_agent.get("agent_id"))

    return ParsedReflectionUpload(
        file_name=file_name,
        file_hash=make_file_hash(file_bytes),
        source_uploaded_json=source_uploaded_json,
        uploaded_json=uploaded_json,
        source_json_sha256=_canonical_json_sha256(source_uploaded_json),
        execution_json_sha256=_canonical_json_sha256(uploaded_json),
        comparability_index=comparability_index,
        source_schema_version=source_schema_version,
        schema_version=str(uploaded_json.get("schema_version", "")),
        agent_count=len(agent_ids),
        decision_context_count=len(context.decisions),
        answer_count=len(tasks),
        tick_count=len(ticks),
        memory_count=memory_count,
        memory_agent_count=len(memory_agent_ids),
        source_status_counts=classify_reflection_source_statuses(
            source_uploaded_json,
            uploaded_json,
        ),
        source_warnings=_capture_warnings(
            source_uploaded_json, source_schema_version
        ),
    )
