from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reflection_engine.Reflection_engine_main.table_registry import (
    INPUT_SCHEMA_VERSION,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    CONTROLLED_COHORT_SCHEMA_VERSION,
    MEASUREMENT_SCHEMA_VERSION,
    V3_TABLE_SCHEMA_VERSION,
    build_controlled_cohorts,
    validate_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.terminal_logger import (
    ReflectionTerminalLogger,
    coerce_terminal_logger,
    error_fields,
)

from shared_json_io import platform_io

V3_DRAFT_SCHEMA_VERSION = "reflection_measurement_draft"
V3_ARTIFACT_SCHEMA_VERSION = "reflection_run_artifact"
V3_UPLOADED_CONTENT_SCHEMA_VERSION = "reflection_uploaded_content"
V3_RESULT_SCHEMA_VERSION = "reflection_descriptive_results"
SAVED_RUN_SUMMARY_SCHEMA_VERSION = "reflection_saved_run_summary"


class UnsupportedReflectionArtifactError(ValueError):
    """Raised when saved content is not the one canonical Reflection contract."""


def _json_detach(value: Any) -> Any:
    """Return a finite JSON copy suitable for immutable stored artifacts."""

    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Stored Reflection content must be finite JSON.") from exc


@dataclass(frozen=True)
class ReflectionRunRecord:
    run_id: str
    run_dir: Path
    artifact_path: Path
    uploaded_content_path: Path
    created_at_utc: str
    uploaded_file_name: str
    uploaded_file_hash: str
    result: dict[str, Any]
    uploaded_json: dict[str, Any]
    source_uploaded_json: dict[str, Any]
    revision: int
    measurement: dict[str, Any]
    cohort_results: dict[str, Any]


@dataclass(frozen=True)
class ReflectionMeasurementDraftRecord:
    run_id: str
    run_dir: Path
    draft_path: Path
    uploaded_content_path: Path
    created_at_utc: str
    updated_at_utc: str
    uploaded_file_name: str
    uploaded_file_hash: str
    uploaded_json: dict[str, Any]
    source_uploaded_json: dict[str, Any]
    measurement: dict[str, Any]
    agent_type_states: dict[str, Any]
    revision: int
    status: str


@dataclass(frozen=True)
class ReflectionSavedRunSummary:
    run_id: str
    run_dir: Path
    kind: str
    created_at_utc: str
    uploaded_file_name: str
    uploaded_file_hash: str
    status: str
    revision: int
    agent_type_applied: int
    agent_type_total: int


class ReflectionRunStore:
    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        terminal_logger: ReflectionTerminalLogger | None = None,
    ) -> None:
        if base_dir is None:
            base_dir = Path(__file__).resolve().parents[1] / "Reflection_result"
        self.base_dir = Path(base_dir)
        self.terminal_logger = coerce_terminal_logger(terminal_logger)

    def create_run_id(self, file_hash: str) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        return f"{timestamp}_{file_hash[:10]}"

    def list_saved_summaries(
        self,
    ) -> tuple[list[ReflectionSavedRunSummary], list[ReflectionSavedRunSummary]]:
        """List card metadata without loading measurements or cohort results."""

        drafts: list[ReflectionSavedRunSummary] = []
        completed: list[ReflectionSavedRunSummary] = []
        if not self.base_dir.exists():
            return drafts, completed
        for run_dir in sorted(self.base_dir.glob("run_*"), reverse=True):
            if not run_dir.is_dir():
                continue
            run_id = run_dir.name.removeprefix("run_")
            summary_path = run_dir / f"run_{run_id}_summary.json"
            summary: dict[str, Any] | None = None
            if summary_path.is_file():
                try:
                    candidate = json.loads(summary_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(candidate, dict)
                        and candidate.get("schema")
                        == SAVED_RUN_SUMMARY_SCHEMA_VERSION
                        and candidate.get("run_id") == run_id
                    ):
                        summary = candidate
                except (OSError, json.JSONDecodeError):
                    summary = None

            draft_path = run_dir / f"run_{run_id}_draft.json"
            artifact_path = run_dir / f"run_{run_id}_artifact.json"
            if draft_path.is_file():
                if summary is None or summary.get("kind") != "measurement_draft":
                    continue
                target = drafts
            elif artifact_path.is_file():
                if summary is None or summary.get("kind") != "completed":
                    continue
                target = completed
            else:
                continue
            target.append(
                ReflectionSavedRunSummary(
                    run_id=run_id,
                    run_dir=run_dir,
                    kind=str(summary.get("kind") or ""),
                    created_at_utc=str(summary.get("created_at_utc") or ""),
                    uploaded_file_name=str(summary.get("uploaded_file_name") or ""),
                    uploaded_file_hash=str(summary.get("uploaded_file_hash") or ""),
                    status=str(summary.get("status") or ""),
                    revision=int(summary.get("revision", 0) or 0),
                    agent_type_applied=int(summary.get("agent_type_applied", 0) or 0),
                    agent_type_total=int(summary.get("agent_type_total", 0) or 0),
                )
            )
        return drafts, completed

    def create_measurement_draft(
        self,
        *,
        run_id: str,
        uploaded_file_name: str,
        uploaded_file_hash: str,
        uploaded_json: dict[str, Any],
        source_uploaded_json: dict[str, Any],
        measurement: dict[str, Any],
    ) -> ReflectionMeasurementDraftRecord:
        """Persist one immutable symbolic measurement before controls."""

        try:
            record = self._create_measurement_draft_body(
                run_id=run_id,
                uploaded_file_name=uploaded_file_name,
                uploaded_file_hash=uploaded_file_hash,
                uploaded_json=uploaded_json,
                source_uploaded_json=source_uploaded_json,
                measurement=measurement,
            )
        except Exception as exc:
            self.terminal_logger.sync.error(
                "draft_save_failed",
                operation="create_measurement_draft",
                draft_run_id=run_id,
                preserved_draft=(self.base_dir / f"run_{run_id}").exists(),
                **error_fields(exc),
            )
            raise
        applied = sum(
            state.get("status") == "applied"
            for state in record.agent_type_states.values()
        )
        self.terminal_logger.sync.info(
            "draft_saved",
            result="success",
            draft_run_id=run_id,
            revision=record.revision,
            status=record.status,
            agent_types_applied=f"{applied}/{len(record.agent_type_states)}",
            measurement_sha256=record.measurement["measurement_sha256"],
        )
        return record

    def _create_measurement_draft_body(
        self,
        *,
        run_id: str,
        uploaded_file_name: str,
        uploaded_file_hash: str,
        uploaded_json: dict[str, Any],
        source_uploaded_json: dict[str, Any],
        measurement: dict[str, Any],
    ) -> ReflectionMeasurementDraftRecord:
        frozen = validate_reflection_measurement(measurement)
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Draft run_id must be non-empty text.")
        source_digest = self._json_digest(source_uploaded_json)
        execution_digest = self._json_digest(uploaded_json)
        if frozen["source_json_sha256"] != source_digest:
            raise ValueError("Measurement source hash does not match the upload.")
        if frozen["execution_json_sha256"] != execution_digest:
            raise ValueError("Measurement execution hash does not match the upload.")

        created_at = datetime.now(timezone.utc).isoformat()
        run_dir = self.base_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=False)
        draft_path = run_dir / f"run_{run_id}_draft.json"
        uploaded_path = run_dir / f"run_{run_id}_uploaded_content.json"
        states = {
            row["agent_type_id"]: {
                "agent_type_id": row["agent_type_id"],
                "agent_type": row["agent_type"],
                "normalized_agent_type": row["normalized_agent_type"],
                "status": "not_configured",
                "configuration": None,
                "cohort_result": None,
            }
            for row in frozen["agent_types"]
        }
        uploaded_content = {
            "schema": V3_UPLOADED_CONTENT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": created_at,
            "uploaded_file_name": uploaded_file_name,
            "uploaded_file_hash": uploaded_file_hash,
            "source_uploaded_json": _json_detach(source_uploaded_json),
            "execution_json": _json_detach(uploaded_json),
            "uploaded_json": _json_detach(uploaded_json),
            "source_json_sha256": source_digest,
            "execution_json_sha256": execution_digest,
        }
        draft = {
            "schema": V3_DRAFT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": created_at,
            "updated_at_utc": created_at,
            "uploaded_file_name": uploaded_file_name,
            "uploaded_file_hash": uploaded_file_hash,
            "source_json_sha256": source_digest,
            "execution_json_sha256": execution_digest,
            "measurement_sha256": frozen["measurement_sha256"],
            "status": "awaiting_controls",
            "revision": 0,
            "measurement": frozen,
            "agent_type_states": states,
        }
        self._write_json_atomic(uploaded_path, uploaded_content)
        self._write_json_atomic(draft_path, draft)
        return self._load_measurement_draft_body(run_id)

    def promote_measurement_execution(
        self,
        run_id: str,
        *,
        measurement: dict[str, Any],
    ) -> ReflectionMeasurementDraftRecord:
        """Publish a durable execution into the existing v3 draft contract."""

        if measurement.get("schema") == "reflection_measurement_dataset.v1":
            return self._promote_dataset_execution(run_id, measurement)
        frozen = validate_reflection_measurement(measurement)
        run_dir = self.base_dir / f"run_{run_id}"
        draft_path = run_dir / f"run_{run_id}_draft.json"
        uploaded_path = run_dir / f"run_{run_id}_uploaded_content.json"
        if not run_dir.is_dir() or not uploaded_path.is_file():
            raise FileNotFoundError("Reflection execution input is unavailable.")
        if draft_path.exists():
            existing = self._load_measurement_draft_body(run_id)
            if existing.measurement["measurement_sha256"] != frozen["measurement_sha256"]:
                raise ValueError("Existing Reflection draft contains another measurement.")
            summary_path = run_dir / f"run_{run_id}_summary.json"
            repair_summary = True
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    repair_summary = not (
                        isinstance(summary, dict)
                        and summary.get("schema") == SAVED_RUN_SUMMARY_SCHEMA_VERSION
                        and summary.get("run_id") == run_id
                        and summary.get("kind") == "measurement_draft"
                    )
                except (OSError, json.JSONDecodeError):
                    repair_summary = True
            if repair_summary:
                payload = json.loads(draft_path.read_text(encoding="utf-8"))
                self._write_json_atomic(draft_path, payload)
                existing = self._load_measurement_draft_body(run_id)
            return existing

        uploaded = json.loads(uploaded_path.read_text(encoding="utf-8"))
        if (
            not isinstance(uploaded, dict)
            or uploaded.get("schema")
            != V3_UPLOADED_CONTENT_SCHEMA_VERSION
            or uploaded.get("input_schema_version") != INPUT_SCHEMA_VERSION
            or uploaded.get("run_id") != run_id
        ):
            raise ValueError("Reflection execution upload contract is invalid.")
        source = uploaded.get("source_uploaded_json")
        execution = uploaded.get("execution_json")
        if not isinstance(source, dict) or not isinstance(execution, dict):
            raise ValueError("Reflection execution upload content is incomplete.")
        source_digest = self._json_digest(source)
        execution_digest = self._json_digest(execution)
        if uploaded.get("source_json_sha256") != source_digest:
            raise ValueError("Reflection execution source hash changed.")
        if uploaded.get("execution_json_sha256") != execution_digest:
            raise ValueError("Reflection execution input hash changed.")
        if frozen["source_json_sha256"] != source_digest:
            raise ValueError("Measurement source hash does not match the execution.")
        if frozen["execution_json_sha256"] != execution_digest:
            raise ValueError("Measurement input hash does not match the execution.")

        created_at = str(uploaded.get("created_at_utc") or datetime.now(timezone.utc).isoformat())
        states = {
            row["agent_type_id"]: {
                "agent_type_id": row["agent_type_id"],
                "agent_type": row["agent_type"],
                "normalized_agent_type": row["normalized_agent_type"],
                "status": "not_configured",
                "configuration": None,
                "cohort_result": None,
            }
            for row in frozen["agent_types"]
        }
        draft = {
            "schema": V3_DRAFT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": created_at,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "uploaded_file_name": str(uploaded.get("uploaded_file_name") or ""),
            "uploaded_file_hash": str(uploaded.get("uploaded_file_hash") or ""),
            "source_json_sha256": source_digest,
            "execution_json_sha256": execution_digest,
            "measurement_sha256": frozen["measurement_sha256"],
            "status": "awaiting_controls",
            "revision": 0,
            "measurement": frozen,
            "agent_type_states": states,
        }
        self._write_json_atomic(draft_path, draft)
        record = self._load_measurement_draft_body(run_id)
        self.terminal_logger.sync.info(
            "draft_saved",
            result="success",
            operation="promote_measurement_execution",
            draft_run_id=run_id,
            revision=record.revision,
            status=record.status,
            agent_types_applied=f"0/{len(record.agent_type_states)}",
            measurement_sha256=record.measurement["measurement_sha256"],
        )
        return record

    def _promote_dataset_execution(self, run_id: str, measurement: dict[str, Any]):
        run_dir = self.base_dir / f"run_{run_id}"
        uploaded_path = run_dir / f"run_{run_id}_uploaded_content.json"
        uploaded = json.loads(uploaded_path.read_text())
        if measurement["source_json_sha256"] != uploaded["source_json_sha256"]:
            raise ValueError("Dataset measurement source identity changed")
        now = datetime.now(timezone.utc).isoformat()
        states = {
            row["agent_type_id"]: {**row, "status": "not_configured"}
            for row in measurement["agent_types"]
        }
        draft = {
            "schema": "reflection_dataset_draft.v1", "run_id": run_id,
            "created_at_utc": now, "updated_at_utc": now,
            "uploaded_file_name": uploaded["uploaded_file_name"],
            "uploaded_file_hash": uploaded["uploaded_file_hash"],
            "source_json_sha256": uploaded["source_json_sha256"],
            "execution_json_sha256": uploaded["execution_json_sha256"],
            "measurement": measurement,
            "measurement_sha256": measurement["measurement_sha256"],
            "agent_type_states": states, "revision": 0, "status": "awaiting_controls",
        }
        path = run_dir / f"run_{run_id}_draft.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing.get("measurement_sha256") != draft["measurement_sha256"]:
                raise ValueError("Published dataset measurement changed")
        else:
            self._write_json_atomic(path, draft)
        return self._load_measurement_draft_body(run_id)

    def list_measurement_drafts(self) -> list[ReflectionMeasurementDraftRecord]:
        if not self.base_dir.exists():
            return []
        records: list[ReflectionMeasurementDraftRecord] = []
        for run_dir in sorted(self.base_dir.glob("run_*"), reverse=True):
            if not run_dir.is_dir():
                continue
            run_id = run_dir.name.removeprefix("run_")
            draft_path = run_dir / f"run_{run_id}_draft.json"
            if not draft_path.exists():
                continue
            try:
                records.append(self.load_measurement_draft(run_id))
            except Exception:
                continue
        return records

    def load_measurement_draft(self, run_id: str) -> ReflectionMeasurementDraftRecord:
        try:
            record = self._load_measurement_draft_body(run_id)
        except Exception as exc:
            self.terminal_logger.sync.error(
                "draft_load_failed",
                operation="load_measurement_draft",
                draft_run_id=run_id,
                **error_fields(exc),
            )
            raise
        self.terminal_logger.sync.info(
            "draft_loaded",
            result="success",
            draft_run_id=run_id,
            revision=record.revision,
            status=record.status,
            agent_types_applied=sum(
                state.get("status") == "applied"
                for state in record.agent_type_states.values()
            ),
            agent_types_total=len(record.agent_type_states),
        )
        return record

    def _load_measurement_draft_body(
        self,
        run_id: str,
    ) -> ReflectionMeasurementDraftRecord:
        run_dir = self.base_dir / f"run_{run_id}"
        draft_path = run_dir / f"run_{run_id}_draft.json"
        uploaded_path = run_dir / f"run_{run_id}_uploaded_content.json"
        try:
            draft = json.loads(draft_path.read_text(encoding="utf-8"))
            uploaded = json.loads(uploaded_path.read_text(encoding="utf-8"))
            self._validate_measurement_draft(draft, uploaded, run_id=run_id)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Unsupported Reflection v3 measurement draft.") from exc
        return ReflectionMeasurementDraftRecord(
            run_id=run_id,
            run_dir=run_dir,
            draft_path=draft_path,
            uploaded_content_path=uploaded_path,
            created_at_utc=str(draft["created_at_utc"]),
            updated_at_utc=str(draft["updated_at_utc"]),
            uploaded_file_name=str(draft["uploaded_file_name"]),
            uploaded_file_hash=str(draft["uploaded_file_hash"]),
            uploaded_json=uploaded["execution_json"],
            source_uploaded_json=uploaded["source_uploaded_json"],
            measurement=draft["measurement"],
            agent_type_states=draft["agent_type_states"],
            revision=int(draft["revision"]),
            status=str(draft["status"]),
        )

    def apply_measurement_controls(
        self,
        run_id: str,
        *,
        agent_type: str,
        configuration: dict[str, Any],
        expected_revision: int,
    ) -> ReflectionMeasurementDraftRecord:
        """Replace one type's active cohort plan without rerunning measurement."""

        try:
            current, result, updated = self._apply_measurement_controls_body(
                run_id,
                agent_type=agent_type,
                configuration=configuration,
                expected_revision=expected_revision,
            )
        except Exception as exc:
            self.terminal_logger.sync.error(
                "apply_failed",
                operation="apply_controls",
                draft_run_id=run_id,
                agent_type=agent_type,
                expected_revision=expected_revision,
                llm_calls=0,
                preserved_draft=(self.base_dir / f"run_{run_id}").exists(),
                **error_fields(exc),
            )
            raise
        counts = result["counts"]
        self.terminal_logger.sync.info(
            "apply_replacement_completed",
            result="success",
            draft_run_id=run_id,
            agent_type=result["agent_type"],
            agent_type_id=result["agent_type_id"],
            configuration_id=result["configuration"]["configuration_id"],
            cohorts=counts["cohort_count"],
            assigned=counts["assigned_observation_count"],
            unresolved=counts["unresolved_observation_count"],
            revision_from=current.revision,
            revision_to=updated.revision,
            status=updated.status,
            llm_calls=0,
        )
        return updated

    def _apply_measurement_controls_body(
        self,
        run_id: str,
        *,
        agent_type: str,
        configuration: dict[str, Any],
        expected_revision: int,
    ) -> tuple[
        ReflectionMeasurementDraftRecord,
        dict[str, Any],
        ReflectionMeasurementDraftRecord,
    ]:
        current = self._load_measurement_draft_body(run_id)
        if current.revision != int(expected_revision):
            raise ValueError(
                "Reflection draft changed since it was loaded; reload and try again."
            )
        result = build_controlled_cohorts(
            current.measurement,
            agent_type=agent_type,
            configuration=configuration,
            terminal_logger=self.terminal_logger,
        )
        type_id = result["agent_type_id"]
        if type_id not in current.agent_type_states:
            raise ValueError("Applied Agent type is not part of this draft.")
        new_configuration = result["configuration"]
        for other_type_id, other_state in current.agent_type_states.items():
            if other_type_id == type_id or not isinstance(
                other_state.get("configuration"), dict
            ):
                continue
            other_configuration = other_state["configuration"]
            if (
                other_configuration.get("configuration_id")
                == new_configuration["configuration_id"]
                and other_configuration.get("configuration_sha256")
                != new_configuration["configuration_sha256"]
            ):
                raise ValueError("Truncated configuration-ID collision detected.")

        payload = json.loads(current.draft_path.read_text(encoding="utf-8"))
        payload["agent_type_states"][type_id] = {
            "agent_type_id": type_id,
            "agent_type": result["agent_type"],
            "normalized_agent_type": result["normalized_agent_type"],
            "status": "applied",
            "configuration": result["configuration"],
            "cohort_result": result,
        }
        payload["revision"] = current.revision + 1
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["status"] = (
            "ready_to_finalize"
            if payload["agent_type_states"]
            and all(
                state.get("status") == "applied"
                for state in payload["agent_type_states"].values()
            )
            else "awaiting_controls"
        )
        self._write_json_atomic(current.draft_path, payload)
        return current, result, self._load_measurement_draft_body(run_id)

    def clear_measurement_controls(
        self,
        run_id: str,
        *,
        agent_type_id: str,
        expected_revision: int,
    ) -> ReflectionMeasurementDraftRecord:
        """Return one applied Agent type to its unconfigured draft state."""

        try:
            current, updated = self._clear_measurement_controls_body(
                run_id,
                agent_type_id=agent_type_id,
                expected_revision=expected_revision,
            )
        except Exception as exc:
            self.terminal_logger.sync.error(
                "clear_controls_failed",
                operation="clear_controls",
                draft_run_id=run_id,
                agent_type_id=agent_type_id,
                expected_revision=expected_revision,
                llm_calls=0,
                preserved_draft=(self.base_dir / f"run_{run_id}").exists(),
                **error_fields(exc),
            )
            raise
        self.terminal_logger.sync.info(
            "controls_cleared",
            result="success",
            draft_run_id=run_id,
            agent_type_id=agent_type_id,
            revision_from=current.revision,
            revision_to=updated.revision,
            status=updated.status,
            llm_calls=0,
        )
        return updated

    def _clear_measurement_controls_body(
        self,
        run_id: str,
        *,
        agent_type_id: str,
        expected_revision: int,
    ) -> tuple[ReflectionMeasurementDraftRecord, ReflectionMeasurementDraftRecord]:
        current = self._load_measurement_draft_body(run_id)
        if current.revision != int(expected_revision):
            raise ValueError(
                "Reflection draft changed since it was loaded; reload and try again."
            )
        type_id = str(agent_type_id or "").strip()
        state = current.agent_type_states.get(type_id)
        if not isinstance(state, dict):
            raise ValueError("Cleared Agent type is not part of this draft.")
        if state.get("status") != "applied":
            raise ValueError("Agent type controls are already not configured.")

        payload = json.loads(current.draft_path.read_text(encoding="utf-8"))
        payload["agent_type_states"][type_id] = {
            "agent_type_id": type_id,
            "agent_type": state["agent_type"],
            "normalized_agent_type": state["normalized_agent_type"],
            "status": "not_configured",
            "configuration": None,
            "cohort_result": None,
        }
        payload["revision"] = current.revision + 1
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["status"] = "awaiting_controls"
        self._write_json_atomic(current.draft_path, payload)
        return current, self._load_measurement_draft_body(run_id)

    def reset_measurement_controls(
        self,
        run_id: str,
        *,
        expected_revision: int,
    ) -> ReflectionMeasurementDraftRecord:
        """Clear every applied Agent type without rerunning measurement."""

        try:
            current, updated = self._reset_measurement_controls_body(
                run_id,
                expected_revision=expected_revision,
            )
        except Exception as exc:
            self.terminal_logger.sync.error(
                "reset_controls_failed",
                operation="reset_controls",
                draft_run_id=run_id,
                expected_revision=expected_revision,
                llm_calls=0,
                preserved_draft=(self.base_dir / f"run_{run_id}").exists(),
                **error_fields(exc),
            )
            raise
        self.terminal_logger.sync.info(
            "controls_reset",
            result="success",
            draft_run_id=run_id,
            agent_types_reset=len(current.agent_type_states),
            revision_from=current.revision,
            revision_to=updated.revision,
            status=updated.status,
            llm_calls=0,
        )
        return updated

    def _reset_measurement_controls_body(
        self,
        run_id: str,
        *,
        expected_revision: int,
    ) -> tuple[ReflectionMeasurementDraftRecord, ReflectionMeasurementDraftRecord]:
        current = self._load_measurement_draft_body(run_id)
        if current.revision != int(expected_revision):
            raise ValueError(
                "Reflection draft changed since it was loaded; reload and try again."
            )
        if not any(
            state.get("status") == "applied"
            for state in current.agent_type_states.values()
        ):
            raise ValueError("Cohort controls are already reset.")

        payload = json.loads(current.draft_path.read_text(encoding="utf-8"))
        payload["agent_type_states"] = self._blank_measurement_agent_type_states(
            current.measurement
        )
        payload["revision"] = current.revision + 1
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["status"] = "awaiting_controls"
        self._write_json_atomic(current.draft_path, payload)
        return current, self._load_measurement_draft_body(run_id)

    def restart_measurement_controls(
        self,
        run_id: str,
        *,
        expected_revision: int,
    ) -> ReflectionMeasurementDraftRecord:
        """Reopen one completed v3 run as a blank, zero-LLM controls draft."""

        try:
            completed, restarted = self._restart_measurement_controls_body(
                run_id,
                expected_revision=expected_revision,
            )
        except Exception as exc:
            self.terminal_logger.sync.error(
                "restart_controls_failed",
                operation="restart_controls",
                run_id=run_id,
                expected_revision=expected_revision,
                llm_calls=0,
                preserved_artifact=(
                    self.base_dir / f"run_{run_id}" / f"run_{run_id}_artifact.json"
                ).exists(),
                **error_fields(exc),
            )
            raise
        self.terminal_logger.sync.info(
            "controls_restart_started",
            result="success",
            run_id=run_id,
            measurement_sha256=restarted.measurement["measurement_sha256"],
            revision_from=completed.revision,
            revision_to=restarted.revision,
            status=restarted.status,
            llm_calls=0,
        )
        return restarted

    def _restart_measurement_controls_body(
        self,
        run_id: str,
        *,
        expected_revision: int,
    ) -> tuple[ReflectionRunRecord, ReflectionMeasurementDraftRecord]:
        completed = self.load_run(run_id)
        if completed.revision != int(expected_revision):
            raise ValueError(
                "Completed Reflection changed since it was loaded; reload and try again."
            )

        draft_path = completed.run_dir / f"run_{run_id}_draft.json"
        if draft_path.exists():
            raise ValueError("Cohort controls are already being redesigned.")

        now = datetime.now(timezone.utc).isoformat()
        source_digest = self._json_digest(completed.source_uploaded_json)
        execution_digest = self._json_digest(completed.uploaded_json)
        draft = {
            "schema": V3_DRAFT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": completed.created_at_utc,
            "updated_at_utc": now,
            "uploaded_file_name": completed.uploaded_file_name,
            "uploaded_file_hash": completed.uploaded_file_hash,
            "source_json_sha256": source_digest,
            "execution_json_sha256": execution_digest,
            "measurement_sha256": completed.measurement["measurement_sha256"],
            "status": "awaiting_controls",
            "revision": completed.revision + 1,
            "measurement": _json_detach(completed.measurement),
            "agent_type_states": self._blank_measurement_agent_type_states(
                completed.measurement
            ),
        }
        self._write_json_atomic(draft_path, draft)
        return completed, self._load_measurement_draft_body(run_id)

    @staticmethod
    def _blank_measurement_agent_type_states(
        measurement: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        return {
            row["agent_type_id"]: {
                "agent_type_id": row["agent_type_id"],
                "agent_type": row["agent_type"],
                "normalized_agent_type": row["normalized_agent_type"],
                "status": "not_configured",
                "configuration": None,
                "cohort_result": None,
            }
            for row in measurement["agent_types"]
        }

    def finalize_measurement_draft(
        self,
        run_id: str,
        *,
        expected_revision: int,
    ) -> ReflectionRunRecord:
        """Validate and publish deterministic v3 descriptive results."""

        try:
            completed = self._finalize_measurement_draft_body(
                run_id,
                expected_revision=expected_revision,
            )
        except Exception as exc:
            self.terminal_logger.sync.error(
                "finalization_failed",
                operation="finish_measurement_draft",
                draft_run_id=run_id,
                expected_revision=expected_revision,
                llm_calls=0,
                preserved_draft=(
                    self.base_dir / f"run_{run_id}" / f"run_{run_id}_draft.json"
                ).exists(),
                **error_fields(exc),
            )
            raise
        counts = completed.result.get("counts", {})
        self.terminal_logger.sync.info(
            "finalization_completed",
            result="success",
            run_id=run_id,
            revision=expected_revision,
            agent_types=counts.get("agent_type_count", 0),
            cohorts=counts.get("cohort_count", 0),
            observations=counts.get("observation_count", 0),
            unresolved=counts.get("unresolved_observation_count", 0),
            artifact_schema=V3_ARTIFACT_SCHEMA_VERSION,
            llm_calls=0,
        )
        return completed

    def _finalize_measurement_draft_body(
        self,
        run_id: str,
        *,
        expected_revision: int,
    ) -> ReflectionRunRecord:
        current = self._load_measurement_draft_body(run_id)
        if current.revision != int(expected_revision):
            raise ValueError(
                "Reflection draft changed since finalisation began; reload and try again."
            )
        if current.status != "ready_to_finalize":
            raise ValueError(
                "Every detected simulated Agent type must be explicitly applied."
            )

        cohort_results: dict[str, dict[str, Any]] = {}
        for type_id in sorted(current.agent_type_states):
            state = current.agent_type_states[type_id]
            if state.get("status") != "applied" or not isinstance(
                state.get("configuration"), dict
            ):
                raise ValueError("Every Agent type requires one applied configuration.")
            rebuilt = build_controlled_cohorts(
                current.measurement,
                agent_type=state["agent_type"],
                configuration=state["configuration"],
                terminal_logger=self.terminal_logger,
            )
            if rebuilt != state.get("cohort_result"):
                raise ValueError("Saved cohort result failed deterministic replay.")
            self.terminal_logger.sync.info(
                "deterministic_replay",
                result="success",
                draft_run_id=run_id,
                agent_type=rebuilt["agent_type"],
                agent_type_id=rebuilt["agent_type_id"],
                configuration_id=rebuilt["configuration"]["configuration_id"],
                cohorts=rebuilt["counts"]["cohort_count"],
                llm_calls=0,
            )
            cohort_results[type_id] = rebuilt

        self._validate_v3_result_id_collisions(cohort_results)

        result = self._package_v3_results(current.measurement, cohort_results)
        artifact_path = current.run_dir / f"run_{run_id}_artifact.json"
        prior_artifact = (
            json.loads(artifact_path.read_text(encoding="utf-8"))
            if artifact_path.exists()
            else None
        )
        artifact = {
            "schema": V3_ARTIFACT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": current.created_at_utc,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "uploaded_file_name": current.uploaded_file_name,
            "uploaded_file_hash": current.uploaded_file_hash,
            "status": "complete",
            "revision": current.revision,
            "measurement_sha256": current.measurement["measurement_sha256"],
            "measurement": current.measurement,
            "cohort_results": cohort_results,
            "result": result,
        }
        self._write_json_atomic(artifact_path, artifact)
        self.terminal_logger.sync.debug(
            "artifact_written",
            result="success",
            run_id=run_id,
            artifact_schema=V3_ARTIFACT_SCHEMA_VERSION,
            revision=current.revision,
        )
        try:
            completed = self.load_run(run_id)
        except Exception:
            if prior_artifact is not None:
                self._write_json_atomic(artifact_path, prior_artifact)
            raise
        self.terminal_logger.sync.info(
            "artifact_published",
            result="success",
            run_id=run_id,
            artifact_schema=V3_ARTIFACT_SCHEMA_VERSION,
            revision=current.revision,
        )
        if prior_artifact is not None:
            self.terminal_logger.sync.info(
                "controls_replacement_published",
                result="success",
                run_id=run_id,
                revision=current.revision,
                measurement_sha256=current.measurement["measurement_sha256"],
                llm_calls=0,
            )
        current.draft_path.unlink()
        return completed

    def list_runs(self) -> list[ReflectionRunRecord]:
        if not self.base_dir.exists():
            return []

        records: list[ReflectionRunRecord] = []
        for run_dir in sorted(self.base_dir.glob("run_*"), reverse=True):
            if not run_dir.is_dir():
                continue
            run_id = run_dir.name.removeprefix("run_")
            draft_path = run_dir / f"run_{run_id}_draft.json"
            if draft_path.exists():
                try:
                    self._load_measurement_draft_body(run_id)
                except (FileNotFoundError, ValueError):
                    pass
                else:
                    # A replacement draft is the active representation of this
                    # run. Keep the prior artifact only as a publication fallback.
                    continue
            artifact_path = run_dir / f"run_{run_id}_artifact.json"
            uploaded_path = run_dir / f"run_{run_id}_uploaded_content.json"
            if not artifact_path.exists() or not uploaded_path.exists():
                continue
            try:
                records.append(self.load_run(run_id))
            except Exception:
                continue
        return records

    def load_run(self, run_id: str) -> ReflectionRunRecord:
        run_dir = self.base_dir / f"run_{run_id}"
        artifact_path = run_dir / f"run_{run_id}_artifact.json"
        uploaded_path = run_dir / f"run_{run_id}_uploaded_content.json"

        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            uploaded = json.loads(uploaded_path.read_text(encoding="utf-8"))
            self._validate_v3_artifact(artifact, uploaded, run_id=run_id)
            return ReflectionRunRecord(
                run_id=run_id,
                run_dir=run_dir,
                artifact_path=artifact_path,
                uploaded_content_path=uploaded_path,
                created_at_utc=str(artifact.get("created_at_utc", "")),
                uploaded_file_name=str(artifact.get("uploaded_file_name", "")),
                uploaded_file_hash=str(artifact.get("uploaded_file_hash", "")),
                result=artifact["result"],
                uploaded_json=uploaded["execution_json"],
                source_uploaded_json=uploaded["source_uploaded_json"],
                revision=int(artifact["revision"]),
                measurement=artifact["measurement"],
                cohort_results=artifact["cohort_results"],
            )
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            raise UnsupportedReflectionArtifactError(
                "Unsupported reflection artifact."
            ) from exc

    def delete_run(self, run_id: str) -> Path:
        from .accepted_atomic_reuse import assert_unreferenced,lineage_guard
        with lineage_guard(self.base_dir):
            assert_unreferenced(self.base_dir,run_id)
            return self._delete_run_unlocked(run_id)

    def _delete_run_unlocked(self, run_id: str) -> Path:
        """Permanently remove one validated saved-run directory."""

        from reflection_engine.Reflection_engine_main.reflection_execution_store import (
            ReflectionExecutionStore,
        )

        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be non-empty text.")
        if run_id != run_id.strip() or Path(run_id).name != run_id:
            raise ValueError("run_id must identify one direct saved-run child.")
        if run_id in {".", ".."} or "\\" in run_id:
            raise ValueError("run_id contains an unsafe path component.")
        if ReflectionExecutionStore(self.base_dir).active_run_id() in {
            run_id,
            "unknown",
        }:
            raise ValueError("An active Reflection analysis cannot be deleted.")

        run_dir = self.base_dir / f"run_{run_id}"
        if not run_dir.exists():
            raise FileNotFoundError(f"Saved reflection run {run_id!r} was not found.")
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise ValueError("Saved reflection run must be a real directory.")

        base_dir = self.base_dir.resolve()
        resolved_run_dir = run_dir.resolve()
        if resolved_run_dir.parent != base_dir:
            raise ValueError("Saved reflection run is outside the run store.")

        # A directory shown by the UI must still be a complete loadable run or
        # draft at deletion time. This closes the window between list and click.
        if (run_dir / f"run_{run_id}_draft.json").is_file():
            self.load_measurement_draft(run_id)
        else:
            self.load_run(run_id)
        shutil.rmtree(resolved_run_dir)
        return resolved_run_dir

    @staticmethod
    def _validate_v3_result_id_collisions(
        cohort_results: dict[str, dict[str, Any]],
    ) -> None:
        registries: dict[str, dict[str, str]] = {
            "configuration": {},
            "cohort": {},
            "contrast": {},
        }

        def register(kind: str, displayed_id: Any, digest: Any) -> None:
            identity = str(displayed_id or "")
            full_digest = str(digest or "")
            if not identity or len(full_digest) != 64:
                raise ValueError(f"{kind.title()} identity is incomplete.")
            prior = registries[kind].setdefault(identity, full_digest)
            if prior != full_digest:
                raise ValueError(f"Truncated {kind}-ID collision detected.")

        for result in cohort_results.values():
            configuration = result["configuration"]
            register(
                "configuration",
                configuration["configuration_id"],
                configuration["configuration_sha256"],
            )
            for cohort in result["cohort_catalog"].values():
                register("cohort", cohort["cohort_id"], cohort["cohort_sha256"])
            for contrast in result["controlled_contrasts"]:
                register(
                    "contrast",
                    contrast["contrast_id"],
                    contrast["contrast_sha256"],
                )

    @staticmethod
    def _package_v3_results(
        measurement: dict[str, Any],
        cohort_results: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        applied_controls = []
        cohort_definitions = []
        memberships = []
        action_distributions = []
        lowlevel_compositions = []
        contrasts = []
        unresolved = []
        for type_id in sorted(cohort_results):
            result = cohort_results[type_id]
            applied_controls.append(
                {
                    **result["configuration"],
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
            )
            cohort_definitions.extend(result["cohort_catalog"].values())
            memberships.extend(result["observation_memberships"])
            action_distributions.extend(result["action_distributions"])
            lowlevel_compositions.extend(result["lowlevel_composition"])
            contrasts.extend(result["controlled_contrasts"])
            unresolved.extend(
                {
                    **row,
                    "agent_type_id": type_id,
                    "table_schema": V3_TABLE_SCHEMA_VERSION,
                }
                for row in result["unresolved_observations"]
            )
        result = {
            "schema": V3_RESULT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": measurement["run_id"],
            "measurement_sha256": measurement["measurement_sha256"],
            "status": "complete",
            "agent_types": _json_detach(measurement["agent_types"]),
            "counts": {
                "agent_type_count": len(cohort_results),
                "observation_count": measurement["counts"][
                    "realised_observation_count"
                ],
                "cohort_count": len(cohort_definitions),
                "unresolved_observation_count": len(unresolved),
            },
            "cohort_results": _json_detach(cohort_results),
            "tables": {
                "applied_control_table": applied_controls,
                "cohort_definition_table": cohort_definitions,
                "cohort_membership_table": memberships,
                "action_distribution_table": action_distributions,
                "lowlevel_composition_table": lowlevel_compositions,
                "controlled_contrast_table": contrasts,
                "unresolved_observation_table": unresolved,
            },
        }
        return _json_detach(result)

    def _validate_measurement_draft(
        self,
        draft: Any,
        uploaded: Any,
        *,
        run_id: str,
    ) -> None:
        if not isinstance(draft, dict) or not isinstance(uploaded, dict):
            raise TypeError("Measurement draft files must contain JSON objects.")
        if draft.get("schema") == "reflection_dataset_draft.v1":
            from reflection_engine.Reflection_engine_main.dataset_measurement import open_measurement
            if draft.get("run_id") != run_id or uploaded.get("run_id") != run_id:
                raise ValueError("Dataset draft identity changed")
            for field, key in (("source_json_sha256", "source_uploaded_json"),
                               ("execution_json_sha256", "execution_json")):
                expected_hash = ReflectionRunStore._json_digest(uploaded[key])
                if uploaded.get(field) != expected_hash or draft.get(field) != expected_hash:
                    raise ValueError("Dataset input identity changed")
            for field in ("source_json_sha256", "execution_json_sha256"):
                if draft["measurement"].get(field) != draft.get(field):
                    raise ValueError("Dataset measurement input fingerprint changed")
            with open_measurement(draft["measurement"]):
                pass
            if draft["measurement_sha256"] != draft["measurement"]["measurement_sha256"]:
                raise ValueError("Dataset measurement identity changed")
            return
        expected = {
            "schema": V3_DRAFT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": run_id,
        }
        for field, expected_value in expected.items():
            if draft.get(field) != expected_value:
                raise ValueError(f"Measurement draft {field} is unsupported.")
        if uploaded.get("schema") != V3_UPLOADED_CONTENT_SCHEMA_VERSION:
            raise ValueError("Measurement uploaded-content schema is unsupported.")
        if uploaded.get("input_schema_version") != INPUT_SCHEMA_VERSION:
            raise ValueError("Measurement upload input schema is unsupported.")
        if uploaded.get("run_id") != run_id:
            raise ValueError("Measurement upload run_id changed.")
        source = uploaded.get("source_uploaded_json")
        execution = uploaded.get("execution_json")
        if not isinstance(source, dict) or not isinstance(execution, dict):
            raise TypeError("Measurement draft must preserve source and execution JSON.")
        source_digest = ReflectionRunStore._json_digest(source)
        execution_digest = ReflectionRunStore._json_digest(execution)
        if uploaded.get("source_json_sha256") != source_digest:
            raise ValueError("Measurement draft source JSON hash changed.")
        if uploaded.get("execution_json_sha256") != execution_digest:
            raise ValueError("Measurement draft execution JSON hash changed.")
        if draft.get("source_json_sha256") != source_digest:
            raise ValueError("Measurement draft source identity is inconsistent.")
        if draft.get("execution_json_sha256") != execution_digest:
            raise ValueError("Measurement draft execution identity is inconsistent.")

        measurement = validate_reflection_measurement(draft.get("measurement"))
        if measurement["measurement_sha256"] != draft.get("measurement_sha256"):
            raise ValueError("Measurement draft hash binding changed.")
        if measurement["source_json_sha256"] != source_digest:
            raise ValueError("Measurement and source upload hashes differ.")
        if measurement["execution_json_sha256"] != execution_digest:
            raise ValueError("Measurement and execution upload hashes differ.")

        revision = draft.get("revision")
        if not isinstance(revision, int) or revision < 0:
            raise ValueError("Measurement draft revision is invalid.")
        states = draft.get("agent_type_states")
        if not isinstance(states, dict):
            raise TypeError("Measurement draft Agent-type states must be an object.")
        expected_ids = {row["agent_type_id"] for row in measurement["agent_types"]}
        if set(states) != expected_ids:
            raise ValueError("Measurement draft Agent-type coverage changed.")
        applied_count = 0
        for type_id, state in states.items():
            if not isinstance(state, dict) or state.get("agent_type_id") != type_id:
                raise ValueError("Measurement draft Agent-type identity mismatch.")
            status = state.get("status")
            if status == "not_configured":
                if state.get("configuration") is not None or state.get("cohort_result") is not None:
                    raise ValueError("An unapplied Agent type contains an active plan.")
                continue
            if status != "applied":
                raise ValueError("Measurement draft Agent-type status is unsupported.")
            applied_count += 1
            result = state.get("cohort_result")
            if not isinstance(result, dict) or result.get("schema") != CONTROLLED_COHORT_SCHEMA_VERSION:
                raise ValueError("Applied Agent type is missing its cohort result.")
            rebuilt = build_controlled_cohorts(
                measurement,
                agent_type=state["agent_type"],
                configuration=state.get("configuration"),
                terminal_logger=self.terminal_logger,
            )
            if rebuilt != result:
                raise ValueError("Applied cohort plan failed deterministic replay.")
        expected_status = (
            "ready_to_finalize"
            if states and applied_count == len(states)
            else "awaiting_controls"
        )
        if draft.get("status") != expected_status:
            raise ValueError("Measurement draft lifecycle status is stale.")

    def _validate_v3_artifact(
        self,
        artifact: Any,
        uploaded: Any,
        *,
        run_id: str,
    ) -> None:
        if not isinstance(artifact, dict) or not isinstance(uploaded, dict):
            raise TypeError("Reflection v3 files must contain JSON objects.")
        expected = {
            "schema": V3_ARTIFACT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema": V3_TABLE_SCHEMA_VERSION,
            "run_id": run_id,
            "status": "complete",
        }
        for field, expected_value in expected.items():
            if artifact.get(field) != expected_value:
                raise ValueError(f"Reflection v3 artifact {field} is unsupported.")
        if not isinstance(artifact.get("revision"), int) or artifact["revision"] < 0:
            raise ValueError("Reflection v3 artifact revision is invalid.")
        if uploaded.get("schema") != V3_UPLOADED_CONTENT_SCHEMA_VERSION:
            raise ValueError("Reflection v3 upload schema is unsupported.")
        if uploaded.get("input_schema_version") != INPUT_SCHEMA_VERSION:
            raise ValueError("Reflection v3 upload input schema is unsupported.")
        if uploaded.get("run_id") != run_id:
            raise ValueError("Reflection v3 upload run_id changed.")
        source = uploaded.get("source_uploaded_json")
        execution = uploaded.get("execution_json")
        if not isinstance(source, dict) or not isinstance(execution, dict):
            raise TypeError("Reflection v3 upload must preserve source and execution JSON.")
        if uploaded.get("source_json_sha256") != ReflectionRunStore._json_digest(source):
            raise ValueError("Reflection v3 source upload hash changed.")
        if uploaded.get("execution_json_sha256") != ReflectionRunStore._json_digest(execution):
            raise ValueError("Reflection v3 execution upload hash changed.")
        measurement = validate_reflection_measurement(artifact.get("measurement"))
        if measurement["measurement_sha256"] != artifact.get("measurement_sha256"):
            raise ValueError("Reflection v3 measurement identity changed.")
        cohort_results = artifact.get("cohort_results")
        if not isinstance(cohort_results, dict):
            raise TypeError("Reflection v3 cohort results must be an object.")
        expected_type_ids = {row["agent_type_id"] for row in measurement["agent_types"]}
        if set(cohort_results) != expected_type_ids:
            raise ValueError("Reflection v3 completed Agent-type coverage changed.")
        for type_id, saved in cohort_results.items():
            if not isinstance(saved, dict):
                raise TypeError("Reflection v3 cohort result must be an object.")
            rebuilt = build_controlled_cohorts(
                measurement,
                agent_type=saved.get("agent_type"),
                configuration=saved.get("configuration"),
                terminal_logger=self.terminal_logger,
            )
            if rebuilt != saved or rebuilt["agent_type_id"] != type_id:
                raise ValueError("Reflection v3 cohort result failed deterministic replay.")
        ReflectionRunStore._validate_v3_result_id_collisions(cohort_results)
        expected_result = ReflectionRunStore._package_v3_results(
            measurement, cohort_results
        )
        if artifact.get("result") != expected_result:
            raise ValueError("Reflection v3 descriptive result package changed.")

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        def write_one(target: Path, value: dict[str, Any]) -> None:
            data = (
                json.dumps(
                    value,
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target.parent,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                    temporary = Path(handle.name)
                os.replace(temporary, target)
                platform_io.sync_directory(target.parent)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()

        write_one(path, payload)
        run_id = str(payload.get("run_id") or "")
        is_draft = path.name.endswith("_draft.json")
        is_artifact = path.name.endswith("_artifact.json")
        if not run_id or not (is_draft or is_artifact):
            return
        states = dict(payload.get("agent_type_states") or {})
        summary = {
            "schema": SAVED_RUN_SUMMARY_SCHEMA_VERSION,
            "run_id": run_id,
            "kind": "measurement_draft" if is_draft else "completed",
            "created_at_utc": str(payload.get("created_at_utc") or ""),
            "updated_at_utc": str(
                payload.get("updated_at_utc")
                or payload.get("completed_at_utc")
                or payload.get("created_at_utc")
                or ""
            ),
            "uploaded_file_name": str(payload.get("uploaded_file_name") or ""),
            "uploaded_file_hash": str(payload.get("uploaded_file_hash") or ""),
            "status": str(
                payload.get("status")
                or ("complete" if is_artifact else "in_progress")
            ),
            "revision": int(payload.get("revision", 0) or 0),
            "agent_type_applied": sum(
                state.get("status") == "applied" for state in states.values()
            ),
            "agent_type_total": len(states),
        }
        write_one(path.parent / f"run_{run_id}_summary.json", summary)

    @staticmethod
    def _json_digest(payload: Any) -> str:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
