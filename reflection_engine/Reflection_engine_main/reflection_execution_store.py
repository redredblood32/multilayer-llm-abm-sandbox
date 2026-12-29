"""Durable, resumable execution state for Reflection measurement runs."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import tempfile
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    llm_options_for_role,
    llm_options_from_reflection_configuration,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import (
    atomic_checkpoint_policy_sha256,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    policy_from_options,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    MEASUREMENT_SCHEMA_VERSION,
    V3_TABLE_SCHEMA_VERSION,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    V3_UPLOADED_CONTENT_SCHEMA_VERSION,
)
from reflection_engine.Reflection_engine_main.table_registry import INPUT_SCHEMA_VERSION

from shared_json_io import platform_io


EXECUTION_SCHEMA_VERSION = "reflection_measurement_execution"
EXECUTION_CHECKPOINT_SCHEMA_VERSION = "reflection_measurement_execution_checkpoint"
EXECUTION_INPUT_SCHEMA_VERSION = "reflection_measurement_execution_input"
EXECUTION_WORK_SCHEMA_VERSION = "reflection_measurement_execution_work"
EXECUTION_STATUSES = frozenset(
    {"queued", "running", "interrupted", "failed", "completed"}
)
EXECUTION_PHASES = frozenset(
    {"preparing", "decomposition", "consolidation", "finalizing", "publishing"}
)
EXECUTION_PHASE_ORDER = (
    "preparing",
    "decomposition",
    "consolidation",
    "finalizing",
    "publishing",
)
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9_.-]+")
_SENSITIVE_FIELD = re.compile(
    r"(?:api[_-]?key|authorization|access[_-]?token|secret|password|bearer)",
    re.IGNORECASE,
)


class ReflectionExecutionError(RuntimeError):
    """Base error for durable Reflection execution state."""


class ReflectionExecutionProgressError(ReflectionExecutionError):
    """The producer violated the execution progress contract, not its data."""


class ReflectionExecutionBusy(ReflectionExecutionError):
    """Raised when another Reflection measurement owns the execution lock."""


class ReflectionExecutionIncompatible(ReflectionExecutionError):
    """Raised when a saved execution cannot safely continue."""


class ReflectionExecutionCorrupt(ReflectionExecutionError):
    """Raised when immutable execution/checkpoint bindings are corrupt."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ReflectionExecutionError(
            "Reflection execution state must be finite JSON."
        ) from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _safe_component(value: Any) -> str:
    text = _SAFE_COMPONENT.sub("_", str(value or "")).strip("._")
    if not text:
        raise ReflectionExecutionError("Execution checkpoint identity is empty.")
    return text[:180]


def _credential_free(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _credential_free(item)
            for key, item in value.items()
            if (
                str(key).casefold() == "api_key_status"
                or not _SENSITIVE_FIELD.search(str(key))
            )
        }
    if isinstance(value, (list, tuple)):
        return [_credential_free(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ReflectionExecutionError(
        f"Unsupported frozen configuration value: {type(value).__name__}"
    )


def _redacted_error(value: Any) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(
        r"(?i)(authorization|api[-_ ]?key|token|secret|password)\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        text,
    )
    text = re.sub(r"\bsk-[A-Za-z0-9._-]+", "[REDACTED]", text)
    return text[:512]


def _redact_checkpoint_metadata(value: Any, *, field: str = "") -> Any:
    """Redact technical metadata without altering semantic measurement rows."""

    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _SENSITIVE_FIELD.search(key_text):
                continue
            cleaned[key_text] = _redact_checkpoint_metadata(item, field=key_text)
        return cleaned
    if isinstance(value, list):
        return [_redact_checkpoint_metadata(item, field=field) for item in value]
    if isinstance(value, tuple):
        return [_redact_checkpoint_metadata(item, field=field) for item in value]
    if isinstance(value, str) and field.casefold() in {
        "error",
        "failure_detail",
        "technical_detail",
        "exception",
    }:
        return "processing_failure" if value else ""
    return value


def durable_json_replace(path: Path, payload: Any) -> str:
    """Atomically replace one JSON file and fsync both file and directory."""

    data = canonical_json_bytes(payload) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
        platform_io.sync_directory(path.parent)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReflectionExecutionCorrupt(
            f"Invalid execution JSON: {path.name}"
        ) from exc
    if not isinstance(value, dict):
        raise ReflectionExecutionCorrupt(
            f"Execution JSON must be an object: {path.name}"
        )
    canonical_json_bytes(value)
    return value


def reflection_execution_policy_sha256(configuration: Mapping[str, Any]) -> str:
    """Return the semantic compatibility digest for a resumable measurement."""
    policy, _ = _execution_policy(configuration)
    return policy


def source_aware_checkpoint_binding(book):
    from . import labelling_codebook
    from .llm_agents import agent_atomic_labeler as labeler
    from .processing.answer_signal_processing import _deduplicate_answer

    prompt_input = {"codebook_catalogue": {}, "items": []}
    policy = {
        "shared_atomic_policy": atomic_checkpoint_policy_sha256(),
        **book.metadata,
        "batch_prompt": labeler._atomic_batch_prompt(prompt_input),
        "single_prompt": labeler._atomic_prompt({"codebook_catalogue": {}}),
        "kinds": sorted(labelling_codebook.KINDS),
        "levels": sorted(labelling_codebook.LEVELS),
        "signal_fields": labelling_codebook.SIGNAL_FIELDS,
        "implementation": [inspect.getsource(f) for f in (
            type(book).__init__, type(book).route, type(book).prompt_context,
            labeler._validated_step_atoms, _deduplicate_answer,
        )],
    }
    return {**book.metadata, "atomic_policy_sha256": canonical_sha256(policy)}


def _execution_policy(configuration):
    from .labelling_codebook import codebook_from_options

    book = codebook_from_options(configuration)
    binding = source_aware_checkpoint_binding(book) if book else {}
    atomic_policy = binding.get("atomic_policy_sha256") or atomic_checkpoint_policy_sha256()
    return _execution_policy_digest(configuration, atomic_policy), binding


def _execution_policy_digest(configuration, atomic_policy):
    normalized = validate_reflection_llm_configuration(dict(configuration))
    options = llm_options_from_reflection_configuration(normalized)
    consolidation_options = llm_options_for_role(options, "consolidation")
    payload = {
        "algorithm": "reflection_measurement_resume_policy.v1",
        "measurement_schema": MEASUREMENT_SCHEMA_VERSION,
        "table_schema": V3_TABLE_SCHEMA_VERSION,
        "atomic_policy_sha256": atomic_policy,
        "hierarchy_policy_sha256": policy_from_options(
            consolidation_options
        ).compatibility_sha256(),
        "llm_configuration_sha256": canonical_sha256(normalized),
    }
    return canonical_sha256(payload)


def _successful_scope_output(value: Any) -> bool:
    if not isinstance(value, Mapping) or value.get("error"):
        return False
    consolidated = value.get("consolidated")
    if not isinstance(consolidated, Mapping) or consolidated.get("ok") is not True:
        return False
    if consolidated.get("error"):
        return False
    if not isinstance(consolidated.get("categories"), list) or not isinstance(
        consolidated.get("mappings"), list
    ):
        return False
    coverage = consolidated.get("coverage_audit")
    if not isinstance(coverage, Mapping):
        return False
    try:
        valid = int(coverage.get("valid_signal_count") or 0)
        mapped = int(coverage.get("mapped_signal_count") or 0)
        uncovered = int(coverage.get("uncovered_signal_count") or 0)
    except (TypeError, ValueError):
        return False
    if uncovered != 0 or mapped != valid:
        return False
    dictionary = consolidated.get("dictionary")
    return isinstance(dictionary, Mapping) and dictionary.get("status") == "frozen"


@dataclass(frozen=True)
class ReflectionExecutionRecord:
    run_id: str
    run_dir: Path
    payload: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.payload["status"])

    @property
    def phase(self) -> str:
        return str(self.payload["phase"])

    @property
    def uploaded_file_name(self) -> str:
        return str(self.payload["uploaded_file_name"])

    @property
    def uploaded_file_hash(self) -> str:
        return str(self.payload["uploaded_file_hash"])

    @property
    def created_at_utc(self) -> str:
        return str(self.payload["created_at_utc"])

    @property
    def progress_context(self) -> dict[str, Any]:
        return deepcopy(dict(self.payload.get("progress_context") or {}))

    @property
    def progress_snapshot(self) -> dict[str, Any]:
        return deepcopy(dict(self.payload.get("progress_snapshot") or {}))

    @property
    def counts(self) -> dict[str, int]:
        return {
            str(key): int(value or 0)
            for key, value in dict(self.payload.get("counts") or {}).items()
        }

    @property
    def recoverable(self) -> bool:
        from .reflection_continuation import can_retry_failure
        return self.status in {"queued", "interrupted"} or (
            self.status == "failed" and can_retry_failure(self.payload)
        )


@dataclass(frozen=True)
class ReflectionUnavailableExecutionRecord:
    """Small card-safe projection for corrupt internal execution metadata."""

    run_id: str
    run_dir: Path
    payload: dict[str, Any]

    status: str = "failed"
    phase: str = "preparing"
    uploaded_file_name: str = "Saved Reflection analysis"
    uploaded_file_hash: str = ""
    created_at_utc: str = ""
    progress_context: dict[str, Any] = field(default_factory=dict)
    progress_snapshot: dict[str, Any] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    recoverable: bool = False


class _ExecutionLease(AbstractContextManager["_ExecutionLease"]):
    def __init__(self, store: "ReflectionExecutionStore", run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.handle: Any = None

    def __enter__(self) -> "_ExecutionLease":
        self.store.base_dir.mkdir(parents=True, exist_ok=True)
        self.handle = self.store.lock_path.open("a+", encoding="utf-8")
        try:
            platform_io.lock(self.handle, wait=False)
        except BlockingIOError as exc:
            self.handle.close()
            self.handle = None
            raise ReflectionExecutionBusy(
                "Another Reflection analysis is already running."
            ) from exc
        try:
            self.handle.seek(0)
            self.handle.truncate()
            json.dump(
                {
                    "run_id": self.run_id,
                    "pid": os.getpid(),
                    "acquired_at_utc": utc_now_iso(),
                },
                self.handle,
                sort_keys=True,
            )
            self.handle.flush()
            os.fsync(self.handle.fileno())
            self.store.mark_running(self.run_id)
            return self
        except BaseException:
            platform_io.unlock(self.handle)
            self.handle.close()
            self.handle = None
            raise

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            try:
                current = self.store.load(self.run_id)
            except Exception:
                current = None
            if current is not None and current.status == "running":
                self.store.mark_interrupted(
                    self.run_id,
                    error_code="session_interrupted",
                    detail="The page-owned Reflection execution stopped.",
                )
        finally:
            if self.handle is not None:
                platform_io.unlock(self.handle)
                self.handle.close()
                self.handle = None


class ReflectionExecutionCheckpointSession:
    """Execution-bound work artifacts used by both semantic stages."""

    def __init__(
        self,
        store: "ReflectionExecutionStore",
        run_id: str,
        policy_sha256: str,
        *, work_dir: Path | None = None,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.policy_sha256 = policy_sha256
        self.run_dir = store.run_dir(run_id)
        self.work_dir = work_dir or self.run_dir / "measurement_execution"
        self.atomic_dir = self.work_dir / "atomic"
        self.consolidation_dir = self.work_dir / "consolidation"
        self.scope_dir = self.work_dir / "consolidation_scopes"
        self.final_measurement_path = self.work_dir / "final_measurement.json"

    def _work_path(self, stage: str, key: str, input_sha256: str) -> Path:
        return (
            self.work_dir
            / _safe_component(stage)
            / f"{_safe_component(key)}-{input_sha256[:20]}.json"
        )

    def load_work(
        self,
        stage: str,
        key: str,
        input_sha256: str,
    ) -> dict[str, Any] | None:
        path = self._work_path(stage, key, input_sha256)
        if not path.exists():
            return None
        try:
            record = _read_json(path)
        except ReflectionExecutionError:
            return None
        expected = {
            "schema": EXECUTION_WORK_SCHEMA_VERSION,
            "run_id": self.run_id,
            "stage": stage,
            "key": key,
            "input_sha256": input_sha256,
            "policy_sha256": self.policy_sha256,
        }
        if any(record.get(field) != value for field, value in expected.items()):
            return None
        if record.get("status") not in {"validated", "complete"}:
            return None
        output = record.get("output")
        if "output_sha256" in record and record["output_sha256"] != canonical_sha256(output):
            return None
        if isinstance(output, Mapping) and output.get("error"):
            return None
        return deepcopy(output) if isinstance(output, dict) else None

    def save_work(
        self,
        stage: str,
        key: str,
        input_sha256: str,
        output: Mapping[str, Any],
        *,
        status: str = "validated",
    ) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", str(input_sha256 or "")):
            raise ReflectionExecutionError("Execution work input hash is invalid.")
        if status not in {"validated", "complete"}:
            raise ReflectionExecutionError("Execution work status is invalid.")
        path = self._work_path(stage, key, input_sha256)
        record = {
            "schema": EXECUTION_WORK_SCHEMA_VERSION,
            "run_id": self.run_id,
            "stage": stage,
            "key": key,
            "input_sha256": input_sha256,
            "policy_sha256": self.policy_sha256,
            "status": status,
            "saved_at_utc": utc_now_iso(),
            "output": _redact_checkpoint_metadata(deepcopy(dict(output))),
        }
        record["output_sha256"] = canonical_sha256(record["output"])
        if path.exists():
            try:
                existing = _read_json(path)
            except ReflectionExecutionError:
                existing = None
            if existing is not None:
                comparable_fields = (
                    "schema",
                    "run_id",
                    "stage",
                    "key",
                    "input_sha256",
                    "policy_sha256",
                    "status",
                    "output",
                )
                if all(
                    existing.get(field) == record.get(field)
                    for field in comparable_fields
                ):
                    return path
                raise ReflectionExecutionError(
                    "A validated execution checkpoint changed for the same input."
                )
        durable_json_replace(path, record)
        return path

    def load_scope(self, scope_id: str, input_sha256: str) -> dict[str, Any] | None:
        output = self.load_work("consolidation_scopes", scope_id, input_sha256)
        return output if _successful_scope_output(output) else None

    def save_scope(
        self,
        scope_id: str,
        input_sha256: str,
        output: Mapping[str, Any],
    ) -> Path:
        if not _successful_scope_output(output):
            raise ReflectionExecutionError(
                "A consolidation scope can be checkpointed only after strict "
                "semantic validation succeeds."
            )
        return self.save_work(
            "consolidation_scopes",
            scope_id,
            input_sha256,
            output,
            status="complete",
        )

    def load_final_measurement(self) -> dict[str, Any] | None:
        if not self.final_measurement_path.exists():
            return None
        try:
            record = _read_json(self.final_measurement_path)
        except ReflectionExecutionError:
            return None
        if (
            record.get("schema") != EXECUTION_WORK_SCHEMA_VERSION
            or record.get("run_id") != self.run_id
            or record.get("stage") != "final_measurement"
            or record.get("key") != "final_measurement"
            or record.get("policy_sha256") != self.policy_sha256
            or record.get("status") != "complete"
        ):
            return None
        measurement = record.get("output")
        if (
            not isinstance(measurement, dict)
            or record.get("input_sha256") != canonical_sha256(measurement)
        ):
            return None
        return deepcopy(measurement)

    def save_final_measurement(self, measurement: Mapping[str, Any]) -> None:
        record = {
            "schema": EXECUTION_WORK_SCHEMA_VERSION,
            "run_id": self.run_id,
            "stage": "final_measurement",
            "key": "final_measurement",
            "input_sha256": canonical_sha256(measurement),
            "policy_sha256": self.policy_sha256,
            "status": "complete",
            "saved_at_utc": utc_now_iso(),
            "output": deepcopy(dict(measurement)),
        }
        if self.final_measurement_path.exists():
            try:
                existing = _read_json(self.final_measurement_path)
            except ReflectionExecutionError:
                existing = None
            if existing is not None:
                comparable = dict(existing)
                comparable.pop("saved_at_utc", None)
                expected = dict(record)
                expected.pop("saved_at_utc", None)
                if comparable == expected:
                    return
                raise ReflectionExecutionError(
                    "The final measurement checkpoint changed for the same run."
                )
        durable_json_replace(self.final_measurement_path, record)


class ReflectionExecutionStore:
    """Create, validate, list, and advance resumable Reflection executions."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        if base_dir is None:
            base_dir = Path(__file__).resolve().parents[1] / "Reflection_result"
        self.base_dir = Path(base_dir)
        self.lock_path = self.base_dir / ".measurement_execution.lock"

    def run_dir(self, run_id: str) -> Path:
        safe = _safe_component(run_id)
        if safe != run_id:
            raise ReflectionExecutionError("Unsafe Reflection execution run ID.")
        path = self.base_dir / f"run_{run_id}"
        if path.resolve().parent != self.base_dir.resolve():
            raise ReflectionExecutionError("Reflection execution is outside the run store.")
        return path

    def _head_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / f"run_{run_id}_execution.json"

    def _input_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "measurement_execution" / "frozen_input.json"

    def _uploaded_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / f"run_{run_id}_uploaded_content.json"

    def start(
        self,
        *,
        run_id: str,
        uploaded_file_name: str,
        uploaded_file_hash: str,
        source_uploaded_json: Mapping[str, Any],
        execution_json: Mapping[str, Any],
        llm_configuration: Mapping[str, Any],
        progress_context: Mapping[str, Any],
        progress_snapshot: Mapping[str, Any],
        accepted_atomic_manifest: Path | None = None,
    ) -> ReflectionExecutionRecord:
        run_dir = self.run_dir(run_id)
        if run_dir.exists():
            raise FileExistsError(f"Reflection execution {run_id!r} already exists.")
        created_at = utc_now_iso()
        source = deepcopy(dict(source_uploaded_json))
        execution = deepcopy(dict(execution_json))
        configuration = validate_reflection_llm_configuration(
            _credential_free(dict(llm_configuration))
        )
        source_sha = canonical_sha256(source)
        execution_sha = canonical_sha256(execution)
        configuration_sha = canonical_sha256(configuration)
        policy_sha, labelling_binding = _execution_policy(configuration)
        input_payload = {
            "schema": EXECUTION_INPUT_SCHEMA_VERSION,
            "run_id": run_id,
            "source_run_id": str(execution.get("run_id") or ""),
            "source_json_sha256": source_sha,
            "execution_json_sha256": execution_sha,
            "llm_configuration": configuration,
            "llm_configuration_sha256": configuration_sha,
            "policy_sha256": policy_sha,
            **labelling_binding,
        }
        # Keep atomic identity stable. Pin the independent embedding policy in
        # both the frozen input and the digest-protected execution checkpoint.
        progress_context = dict(progress_context)
        progress_context.pop("embedding_sha256", None)
        if configuration.get("consolidation", configuration).get("provider") == "openrouter":
            from .processing.semantic_similarity_merge import hosted_binding
            input_payload["embedding"] = hosted_binding()
            progress_context["embedding_sha256"] = canonical_sha256(input_payload["embedding"])
        if ("accepted_atomic_source" in progress_context) != (accepted_atomic_manifest is not None):
            raise ReflectionExecutionIncompatible("Accepted atomic reuse requires both a source and its seed manifest.")
        if accepted_atomic_manifest is not None:
            input_payload["accepted_atomic_source"] = deepcopy(progress_context["accepted_atomic_source"])
        uploaded = {
            "schema": V3_UPLOADED_CONTENT_SCHEMA_VERSION,
            "input_schema_version": INPUT_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": created_at,
            "uploaded_file_name": str(uploaded_file_name),
            "uploaded_file_hash": str(uploaded_file_hash),
            "source_uploaded_json": source,
            "execution_json": execution,
            "uploaded_json": execution,
            "source_json_sha256": source_sha,
            "execution_json_sha256": execution_sha,
        }
        payload = {
            "schema": EXECUTION_SCHEMA_VERSION,
            "run_id": run_id,
            "source_run_id": str(execution.get("run_id") or ""),
            "created_at_utc": created_at,
            "updated_at_utc": created_at,
            "started_at_utc": None,
            "interrupted_at_utc": None,
            "completed_at_utc": None,
            "uploaded_file_name": str(uploaded_file_name),
            "uploaded_file_hash": str(uploaded_file_hash),
            "source_json_sha256": source_sha,
            "execution_json_sha256": execution_sha,
            "llm_configuration_sha256": configuration_sha,
            "policy_sha256": policy_sha,
            "status": "queued",
            "phase": "preparing",
            "resume_count": 0,
            "checkpoint_sequence": 0,
            "progress_context": deepcopy(dict(progress_context)),
            "progress_snapshot": deepcopy(dict(progress_snapshot)),
            "counts": {
                "decomposition_completed": 0,
                "decomposition_total": 0,
                "consolidation_completed": 0,
                "consolidation_total": 0,
            },
            "failure_code": "",
            "failure_detail": "",
            "failure_recoverable": False,
        }
        payload["updated_at_utc"] = utc_now_iso()
        checkpoint = {
            "schema": EXECUTION_CHECKPOINT_SCHEMA_VERSION,
            "run_id": run_id,
            "sequence": 0,
            "state": payload,
        }
        head = {
            **payload,
            "checkpoint_sha256": canonical_sha256(checkpoint),
        }
        self.base_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=f".run_{run_id}.creating-",
                dir=self.base_dir,
            )
        )
        try:
            durable_json_replace(
                staging_dir / f"run_{run_id}_uploaded_content.json",
                uploaded,
            )
            durable_json_replace(
                staging_dir / "measurement_execution" / "frozen_input.json",
                input_payload,
            )
            durable_json_replace(
                staging_dir
                / "measurement_execution"
                / "checkpoints"
                / "checkpoint-00000000.json",
                checkpoint,
            )
            durable_json_replace(
                staging_dir / f"run_{run_id}_execution.json",
                head,
            )
            if accepted_atomic_manifest is not None:
                from .accepted_atomic_reuse import seed_reuse
                receiver = ReflectionExecutionCheckpointSession(
                    self, run_id, policy_sha, work_dir=staging_dir / "measurement_execution",
                )
                seed_reuse(receiver, input_payload["accepted_atomic_source"], accepted_atomic_manifest)
            os.replace(staging_dir, run_dir)
            platform_io.sync_directory(self.base_dir)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
        return self.load(run_id)

    def start_or_get(
        self,
        *,
        run_id: str,
        uploaded_file_name: str,
        uploaded_file_hash: str,
        source_uploaded_json: Mapping[str, Any],
        execution_json: Mapping[str, Any],
        llm_configuration: Mapping[str, Any],
        progress_context: Mapping[str, Any],
        progress_snapshot: Mapping[str, Any],
        reuse_compatible: bool = True,
    ) -> ReflectionExecutionRecord:
        """Create exactly one matching queued run under the global owner lock."""

        self.base_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as handle:
            try:
                platform_io.lock(handle, wait=False)
            except BlockingIOError as exc:
                raise ReflectionExecutionBusy(
                    "Another Reflection analysis is already running."
                ) from exc
            try:
                for saved in self.list(reconcile=False):
                    if saved.status == "running":
                        self.mark_interrupted(
                            saved.run_id,
                            error_code="owner_missing",
                            detail="The prior page execution is no longer active.",
                        )
                if reuse_compatible:
                    existing = self.find_compatible(
                        uploaded_file_hash=uploaded_file_hash,
                        source_json_sha256=canonical_sha256(
                            dict(source_uploaded_json)
                        ),
                        execution_json_sha256=canonical_sha256(dict(execution_json)),
                        llm_configuration=llm_configuration,
                    )
                    if existing is not None:
                        return existing
                elif self.run_dir(run_id).exists():
                    record = self.load(run_id)
                    expected = (uploaded_file_hash, canonical_sha256(source_uploaded_json),
                                canonical_sha256(execution_json), canonical_sha256(llm_configuration))
                    actual = (record.uploaded_file_hash, record.payload["source_json_sha256"],
                              record.payload["execution_json_sha256"], record.payload["llm_configuration_sha256"])
                    if actual != expected:
                        raise ReflectionExecutionIncompatible("Submission identity has different frozen inputs")
                    return record
                return self.start(
                    run_id=run_id,
                    uploaded_file_name=uploaded_file_name,
                    uploaded_file_hash=uploaded_file_hash,
                    source_uploaded_json=source_uploaded_json,
                    execution_json=execution_json,
                    llm_configuration=llm_configuration,
                    progress_context=progress_context,
                    progress_snapshot=progress_snapshot,
                )
            finally:
                platform_io.unlock(handle)

    def _validate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        value = deepcopy(dict(payload))
        required = {
            "schema",
            "run_id",
            "source_run_id",
            "created_at_utc",
            "updated_at_utc",
            "started_at_utc",
            "interrupted_at_utc",
            "completed_at_utc",
            "uploaded_file_name",
            "uploaded_file_hash",
            "source_json_sha256",
            "execution_json_sha256",
            "llm_configuration_sha256",
            "policy_sha256",
            "status",
            "phase",
            "resume_count",
            "checkpoint_sequence",
            "progress_context",
            "progress_snapshot",
            "counts",
            "failure_code",
            "failure_detail",
            "failure_recoverable",
        }
        if set(value) != required:
            raise ReflectionExecutionError(
                "Reflection execution record fields are invalid."
            )
        if value.get("schema") != EXECUTION_SCHEMA_VERSION:
            raise ReflectionExecutionIncompatible(
                "Unsupported Reflection execution record."
            )
        run_id = str(value.get("run_id") or "")
        self.run_dir(run_id)
        if value.get("status") not in EXECUTION_STATUSES:
            raise ReflectionExecutionError("Invalid Reflection execution status.")
        if value.get("phase") not in EXECUTION_PHASES:
            raise ReflectionExecutionError("Invalid Reflection execution phase.")
        if (
            isinstance(value.get("checkpoint_sequence"), bool)
            or not isinstance(value.get("checkpoint_sequence"), int)
            or int(value["checkpoint_sequence"]) < 0
            or isinstance(value.get("resume_count"), bool)
            or not isinstance(value.get("resume_count"), int)
            or int(value["resume_count"]) < 0
        ):
            raise ReflectionExecutionError("Invalid execution sequence metadata.")
        if not isinstance(value.get("progress_context"), dict) or not isinstance(
            value.get("progress_snapshot"), dict
        ):
            raise ReflectionExecutionError("Invalid execution progress metadata.")
        counts = value.get("counts")
        if not isinstance(counts, dict) or any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in counts.values()
        ):
            raise ReflectionExecutionError("Invalid execution committed-work counts.")
        if not isinstance(value.get("failure_recoverable"), bool):
            raise ReflectionExecutionError("Invalid execution failure classification.")
        for field_name in (
            "run_id",
            "source_run_id",
            "created_at_utc",
            "updated_at_utc",
            "uploaded_file_name",
            "uploaded_file_hash",
            "failure_code",
            "failure_detail",
        ):
            if not isinstance(value.get(field_name), str):
                raise ReflectionExecutionError(
                    f"Invalid execution {field_name}."
                )
        for field_name in (
            "started_at_utc",
            "interrupted_at_utc",
            "completed_at_utc",
        ):
            if value.get(field_name) is not None and not isinstance(
                value.get(field_name), str
            ):
                raise ReflectionExecutionError(
                    f"Invalid execution {field_name}."
                )
        for field in (
            "source_json_sha256",
            "execution_json_sha256",
            "llm_configuration_sha256",
            "policy_sha256",
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", str(value.get(field) or "")):
                raise ReflectionExecutionError(f"Invalid execution {field}.")
        canonical_json_bytes(value)
        return value

    def _commit(self, payload: Mapping[str, Any]) -> ReflectionExecutionRecord:
        value = self._validate(payload)
        sequence = int(value.get("checkpoint_sequence", -1)) + 1
        value["checkpoint_sequence"] = sequence
        value["updated_at_utc"] = utc_now_iso()
        checkpoint = {
            "schema": EXECUTION_CHECKPOINT_SCHEMA_VERSION,
            "run_id": value["run_id"],
            "sequence": sequence,
            "state": value,
        }
        checkpoint_sha = canonical_sha256(checkpoint)
        checkpoint_path = (
            self.run_dir(value["run_id"])
            / "measurement_execution"
            / "checkpoints"
            / f"checkpoint-{sequence:08d}.json"
        )
        durable_json_replace(checkpoint_path, checkpoint)
        head = {**value, "checkpoint_sha256": checkpoint_sha}
        durable_json_replace(self._head_path(value["run_id"]), head)
        return ReflectionExecutionRecord(
            run_id=str(value["run_id"]),
            run_dir=self.run_dir(str(value["run_id"])),
            payload=deepcopy(value),
        )

    def load(self, run_id: str) -> ReflectionExecutionRecord:
        head = _read_json(self._head_path(run_id))
        checkpoint_sha = str(head.pop("checkpoint_sha256", ""))
        try:
            value = self._validate(head)
        except ReflectionExecutionIncompatible:
            raise
        except ReflectionExecutionError as error:
            raise ReflectionExecutionCorrupt("Invalid execution checkpoint metadata.") from error
        sequence = int(value["checkpoint_sequence"])
        checkpoint_path = (
            self.run_dir(run_id)
            / "measurement_execution"
            / "checkpoints"
            / f"checkpoint-{sequence:08d}.json"
        )
        checkpoint = _read_json(checkpoint_path)
        if (
            checkpoint.get("schema") != EXECUTION_CHECKPOINT_SCHEMA_VERSION
            or checkpoint.get("run_id") != run_id
            or checkpoint.get("sequence") != sequence
            or checkpoint.get("state") != value
            or canonical_sha256(checkpoint) != checkpoint_sha
        ):
            raise ReflectionExecutionCorrupt(
                "Execution checkpoint binding is invalid."
            )
        return ReflectionExecutionRecord(run_id, self.run_dir(run_id), value)

    def load_frozen_input(self, run_id: str) -> dict[str, Any]:
        """Validate frozen input for continuing computation under current rules."""
        return self._load_frozen_input(run_id, require_current_policy=True)

    def load_frozen_input_for_reporting(self, run_id: str) -> dict[str, Any]:
        """Read historical audit input without authorising analysis continuation.

        All stored identities, input hashes and reuse manifests are verified.
        A report describes saved results and need not execute today's policy.
        """
        return self._load_frozen_input(run_id, require_current_policy=False)

    def _load_frozen_input(self, run_id: str, *, require_current_policy: bool) -> dict[str, Any]:
        record = self.load(run_id)
        frozen = _read_json(self._input_path(run_id))
        uploaded = _read_json(self._uploaded_path(run_id))
        if frozen.get("schema") != EXECUTION_INPUT_SCHEMA_VERSION:
            raise ReflectionExecutionIncompatible("Execution input format is unsupported.")
        if (
            uploaded.get("schema") != V3_UPLOADED_CONTENT_SCHEMA_VERSION
            or uploaded.get("input_schema_version") != INPUT_SCHEMA_VERSION
            or uploaded.get("run_id") != run_id
            or frozen.get("run_id") != run_id
            or uploaded.get("uploaded_file_name") != record.uploaded_file_name
            or uploaded.get("uploaded_file_hash") != record.uploaded_file_hash
            or uploaded.get("uploaded_json") != uploaded.get("execution_json")
        ):
            raise ReflectionExecutionIncompatible(
                "Saved Reflection execution metadata is invalid."
            )
        if not isinstance(uploaded.get("source_uploaded_json"), dict) or not isinstance(
            uploaded.get("execution_json"), dict
        ):
            raise ReflectionExecutionIncompatible(
                "Saved Reflection execution inputs are incomplete."
            )
        checks = {
            "run_id": run_id,
            "source_json_sha256": canonical_sha256(
                uploaded.get("source_uploaded_json")
            ),
            "execution_json_sha256": canonical_sha256(uploaded.get("execution_json")),
            "llm_configuration_sha256": canonical_sha256(
                frozen.get("llm_configuration")
            ),
        }
        for field, expected in checks.items():
            if frozen.get(field) != expected or record.payload.get(field) != expected:
                raise ReflectionExecutionIncompatible(
                    "Saved Reflection execution inputs no longer match."
                )
        if uploaded["execution_json"].get("schema_version") == "reflection_import.v1":
            from reflection_engine.Reflection_engine_main.imported_dataset import open_dataset
            with open_dataset(uploaded["execution_json"]):
                pass
        current_policy = reflection_execution_policy_sha256(
            dict(frozen.get("llm_configuration") or {})
        ) if require_current_policy else frozen.get("policy_sha256")
        historical = frozen.get("policy_sha256")
        if historical != record.payload.get("policy_sha256"):
            raise ReflectionExecutionIncompatible("Frozen and recorded processing policies differ.")
        upgrade = historical != current_policy
        if upgrade:
            # Recompute the entire prior digest, including model and hierarchy.
            previous = _execution_policy_digest(frozen["llm_configuration"],
                "aff132a38ae02253c650c3a5436ac36c58141e22ac8aaf033d12dc94bba6aafe")
            work = self.run_dir(run_id) / "measurement_execution" / current_policy
            if (historical != previous or uploaded["execution_json"].get("schema_version") != "reflection_import.v1"
                    or (record.phase not in {"preparing", "decomposition"} and not work.is_dir())):
                raise ReflectionExecutionIncompatible("Saved Reflection processing rules are no longer compatible.")
        if "embedding" in frozen or "embedding_sha256" in record.progress_context:
            from .processing.semantic_similarity_merge import hosted_binding
            if (frozen.get("embedding") != hosted_binding() or
                    record.progress_context.get("embedding_sha256") != canonical_sha256(frozen.get("embedding"))):
                raise ReflectionExecutionIncompatible("Saved embedding settings have changed.")
        if "accepted_atomic_source" in frozen or "accepted_atomic_source" in record.progress_context:
            from .accepted_atomic_reuse import validate_reuse
            try:
                validate_reuse(self,run_id,frozen,record)
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:
                raise ReflectionExecutionIncompatible("Accepted atomic reuse artifacts are incomplete or invalid") from error
        return {"record": record, "frozen": frozen, "uploaded": uploaded,
                "upgrade_policy": current_policy if upgrade else None}

    def list(
        self,
        *,
        reconcile: bool = True,
    ) -> list[ReflectionExecutionRecord | ReflectionUnavailableExecutionRecord]:
        active_run_id = self.active_run_id() if reconcile else None
        records: list[
            ReflectionExecutionRecord | ReflectionUnavailableExecutionRecord
        ] = []
        if not self.base_dir.exists():
            return records
        for head_path in sorted(
            self.base_dir.glob("run_*/run_*_execution.json"), reverse=True
        ):
            run_id = head_path.parent.name.removeprefix("run_")
            try:
                record = self.load(run_id)
                if (
                    reconcile
                    and record.status == "running"
                    and active_run_id != run_id
                ):
                    record = self.mark_interrupted(
                        run_id,
                        error_code="owner_missing",
                        detail="The prior page execution is no longer active.",
                    )
                if record.status != "completed":
                    records.append(record)
            except (OSError, ReflectionExecutionError):
                try:
                    created_at = datetime.fromtimestamp(
                        head_path.stat().st_mtime,
                        tz=timezone.utc,
                    ).isoformat()
                except OSError:
                    created_at = utc_now_iso()
                records.append(
                    ReflectionUnavailableExecutionRecord(
                        run_id=run_id,
                        run_dir=head_path.parent,
                        payload={"run_id": run_id},
                        created_at_utc=created_at,
                    )
                )
        return records

    def find_compatible(
        self,
        *,
        uploaded_file_hash: str,
        source_json_sha256: str,
        execution_json_sha256: str,
        llm_configuration: Mapping[str, Any],
    ) -> ReflectionExecutionRecord | None:
        configuration = validate_reflection_llm_configuration(
            _credential_free(dict(llm_configuration))
        )
        configuration_sha = canonical_sha256(configuration)
        policy_sha = reflection_execution_policy_sha256(configuration)
        return next(
            (
                record
                for record in self.list(reconcile=False)
                if record.uploaded_file_hash == uploaded_file_hash
                and record.payload["source_json_sha256"] == source_json_sha256
                and record.payload["execution_json_sha256"] == execution_json_sha256
                and record.payload["llm_configuration_sha256"] == configuration_sha
                and record.payload["policy_sha256"] == policy_sha
                and record.recoverable
            ),
            None,
        )

    def active_run_id(self) -> str | None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as handle:
            try:
                platform_io.lock(handle, wait=False)
            except BlockingIOError:
                handle.seek(0)
                try:
                    value = json.load(handle)
                except (json.JSONDecodeError, OSError):
                    return "unknown"
                return str(value.get("run_id") or "unknown")
            else:
                platform_io.unlock(handle)
                return None

    def lease(self, run_id: str) -> _ExecutionLease:
        return _ExecutionLease(self, run_id)

    def checkpoint_session(self, run_id: str) -> ReflectionExecutionCheckpointSession:
        loaded = self.load_frozen_input(run_id)
        frozen_policy = loaded["frozen"]["policy_sha256"]
        effective_policy = loaded["upgrade_policy"]
        if effective_policy:
            path = self.run_dir(run_id) / "measurement_execution" / effective_policy
            return ReflectionExecutionCheckpointSession(self, run_id, effective_policy, work_dir=path)
        return ReflectionExecutionCheckpointSession(self, run_id, frozen_policy)

    def _change(self, run_id: str, **changes: Any) -> ReflectionExecutionRecord:
        record = self.load(run_id)
        value = deepcopy(record.payload)
        value.update(changes)
        return self._commit(value)

    def mark_running(self, run_id: str) -> ReflectionExecutionRecord:
        from .accepted_atomic_reuse import assert_unreferenced
        from .reflection_continuation import assess_continuation
        loaded = self.load_frozen_input(run_id)
        if not loaded["upgrade_policy"]:
            assert_unreferenced(self.base_dir, run_id)
        record = loaded["record"]
        # Running records are allowed only here, under the exclusive execution lease.
        assessment = assess_continuation(record)
        if record.status != "running" and (not assessment.allowed or assessment.action == "rebuild"):
            raise ReflectionExecutionIncompatible(assessment.message)
        resume_count = int(record.payload.get("resume_count", 0) or 0)
        if record.status in {"interrupted", "failed"}:
            resume_count += 1
        return self._change(
            run_id,
            status="running",
            started_at_utc=record.payload.get("started_at_utc") or utc_now_iso(),
            interrupted_at_utc=None,
            resume_count=resume_count,
            failure_code="",
            failure_detail="",
            failure_recoverable=False,
        )

    def mark_interrupted(
        self,
        run_id: str,
        *,
        error_code: str,
        detail: str,
        progress_snapshot: Mapping[str, Any] | None = None,
    ) -> ReflectionExecutionRecord:
        changes: dict[str, Any] = {
            "status": "interrupted",
            "interrupted_at_utc": utc_now_iso(),
            "failure_code": _safe_component(error_code),
            "failure_detail": _redacted_error(detail),
            "failure_recoverable": True,
        }
        if progress_snapshot is not None:
            changes["progress_snapshot"] = deepcopy(dict(progress_snapshot))
        return self._change(
            run_id,
            **changes,
        )

    def mark_failed(
        self,
        run_id: str,
        *,
        error_code: str,
        detail: str,
        recoverable: bool,
        progress_snapshot: Mapping[str, Any] | None = None,
    ) -> ReflectionExecutionRecord:
        changes: dict[str, Any] = {
            "status": "failed",
            "failure_code": _safe_component(error_code),
            "failure_detail": _redacted_error(detail),
            "failure_recoverable": bool(recoverable),
        }
        if progress_snapshot is not None:
            changes["progress_snapshot"] = deepcopy(dict(progress_snapshot))
        return self._change(
            run_id,
            **changes,
        )

    def mark_completed(
        self,
        run_id: str,
        *,
        progress_snapshot: Mapping[str, Any] | None = None,
    ) -> ReflectionExecutionRecord:
        changes: dict[str, Any] = {
            "status": "completed",
            "phase": "publishing",
            "completed_at_utc": utc_now_iso(),
            "failure_code": "",
            "failure_detail": "",
            "failure_recoverable": False,
        }
        if progress_snapshot is not None:
            changes["progress_snapshot"] = deepcopy(dict(progress_snapshot))
        return self._change(
            run_id,
            **changes,
        )

    def update_progress(
        self,
        run_id: str,
        *,
        phase: str,
        progress_snapshot: Mapping[str, Any] | None = None,
        counts: Mapping[str, int] | None = None,
    ) -> ReflectionExecutionRecord:
        record = self.load(run_id)
        if phase not in EXECUTION_PHASES:
            raise ReflectionExecutionProgressError("Invalid execution progress phase.")
        phase_order = {
            name: index for index, name in enumerate(EXECUTION_PHASE_ORDER)
        }
        current_phase = record.phase
        if phase_order[phase] < phase_order[current_phase]:
            raise ReflectionExecutionProgressError("Execution progress cannot move backwards.")
        merged_counts = dict(record.payload.get("counts") or {})
        for key, raw_value in dict(counts or {}).items():
            count_key = str(key)
            value = max(0, int(raw_value or 0))
            if value < int(merged_counts.get(count_key, 0) or 0):
                raise ReflectionExecutionProgressError(
                    f"Execution progress count {count_key!r} cannot move backwards."
                )
            merged_counts[count_key] = value
        changes: dict[str, Any] = {"phase": phase, "counts": merged_counts}
        if progress_snapshot is not None:
            changes["progress_snapshot"] = deepcopy(dict(progress_snapshot))
        if all(record.payload.get(key) == value for key, value in changes.items()):
            return record
        return self._change(run_id, **changes)

    def delete(self, run_id: str) -> Path:
        from .accepted_atomic_reuse import assert_unreferenced,lineage_guard
        with lineage_guard(self.base_dir):
            assert_unreferenced(self.base_dir,run_id)
            return self._delete_unlocked(run_id)

    def _delete_unlocked(self, run_id: str) -> Path:
        """Delete one inactive execution directory and its retained checkpoints."""

        run_dir = self.run_dir(run_id)
        active_run_id = self.active_run_id()
        try:
            record = self.load(run_id)
        except ReflectionExecutionError:
            record = None
        if (
            (record is not None and record.status == "running")
            or active_run_id in {run_id, "unknown"}
        ):
            raise ReflectionExecutionBusy(
                "An active Reflection analysis cannot be deleted."
            )
        if not run_dir.exists():
            raise ReflectionExecutionError("Reflection execution does not exist.")
        shutil.rmtree(run_dir)
        return run_dir


__all__ = [
    "EXECUTION_SCHEMA_VERSION",
    "ReflectionExecutionBusy",
    "ReflectionExecutionCheckpointSession",
    "ReflectionExecutionCorrupt",
    "ReflectionExecutionError",
    "ReflectionExecutionIncompatible",
    "ReflectionExecutionRecord",
    "ReflectionUnavailableExecutionRecord",
    "ReflectionExecutionStore",
    "canonical_sha256",
    "durable_json_replace",
    "reflection_execution_policy_sha256",
]
