"""Durable project, publication, and lightweight checkpoint contracts.

The project service is intentionally independent of Streamlit and of all three
builder implementations.  It owns fixed project paths and transactional
publication metadata; domain modules remain responsible for validating their
own result payloads before publication.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any, Mapping
from uuid import uuid4

from filelock import FileLock
from shared_json_io import (
    atomic_write_gzip_bytes,
    atomic_write_gzip_from_file,
    load_json as load_stored_json,
    resolve_json_path,
    sha256_uncompressed_path,
)


PROJECT_SCHEMA_VERSION = "pre_simulation_project.v1"
PUBLICATION_SCHEMA_VERSION = "pre_simulation_publication.v1"
CHECKPOINT_SCHEMA_VERSION = "pre_simulation_subsystem_checkpoint.v1"
SUBSYSTEM_SCHEMA_VERSION = "pre_simulation_subsystem.v1"
REGISTRY_SCHEMA_VERSION = "pre_simulation_project_registry.v1"
PROJECT_ROOT_ENV = "PRE_SIMULATION_PROJECT_ROOT"

SUBSYSTEMS = ("profile_builder", "pathway_builder", "network_builder")
CHECKPOINT_STATUSES = {
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
}
SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|authorization|access[_-]?token|secret|password|bearer|"
    r"raw[_-]?(?:response|prompt)|embedding)",
    re.IGNORECASE,
)


class PreSimulationProjectError(RuntimeError):
    """Raised when project state or a publication is invalid."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise PreSimulationProjectError(
            f"{label} must be JSON-compatible and must not contain NaN"
        ) from exc


def _json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError) as exc:
        raise PreSimulationProjectError(
            f"Payload is not valid JSON data: {exc}"
        ) from exc
    return text.encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON number: {token}")


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(262_144), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise PreSimulationProjectError(f"{label} must be a string")
    text = " ".join(value.split())
    if not text:
        raise PreSimulationProjectError(f"{label} must be non-empty")
    return text


def _project_id(value: Any) -> str:
    text = str(value or "").strip()
    if not text.isdigit() or int(text) < 1:
        raise PreSimulationProjectError("Project ID must be a positive integer")
    return str(int(text))


def _subsystem(value: Any) -> str:
    text = str(value or "").strip()
    if text not in SUBSYSTEMS:
        raise PreSimulationProjectError(
            f"Subsystem must be one of: {', '.join(SUBSYSTEMS)}"
        )
    return text


def _relative_path(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    path = PurePosixPath(text)
    if (
        not text
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise PreSimulationProjectError(f"Unsafe relative artifact path: {value!r}")
    return path.as_posix()


def _fingerprint(value: Any) -> str:
    return _sha256_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _non_secret_metadata(value: Any) -> Any:
    """Copy metadata while removing fields that may contain private runtime data."""
    if isinstance(value, Mapping):
        return {
            str(key): _non_secret_metadata(item)
            for key, item in value.items()
            if not SENSITIVE_KEY.search(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [_non_secret_metadata(item) for item in value]
    return _json_copy(value, label="metadata")


def _atomic_write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        return path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_copy(source: Path, destination: Path) -> Path:
    """Copy a file atomically without retaining its contents in memory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as target, source.open("rb") as origin:
            temporary = Path(target.name)
            shutil.copyfileobj(origin, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
        temporary = None
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _stage_publication_artifact(destination: Path, artifact: "ArtifactInput") -> Path:
    """Stage one artifact, compressing JSON without plaintext disk copies."""
    is_json = artifact.relative_path.endswith((".json", ".json.gz"))
    if (artifact.content is None) == (artifact.source_path is None):
        raise PreSimulationProjectError(
            "ArtifactInput requires exactly one of content or source_path"
        )
    if artifact.source_path is not None:
        source = artifact.source_path
        if is_json:
            physical = resolve_json_path(source)
            # Domain validators remain at their call sites; this parse guarantees
            # that invalid JSON is never published or migrated as trusted output.
            load_stored_json(source)
            if physical.name.endswith(".gz"):
                return _atomic_copy(physical, destination)
            return atomic_write_gzip_from_file(physical, destination).path
        if not source.is_file():
            raise FileNotFoundError(source)
        return _atomic_copy(source, destination)
    assert artifact.content is not None
    if is_json:
        try:
            json.loads(
                artifact.content,
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise PreSimulationProjectError(
                f"Published JSON artifact is invalid: {artifact.relative_path}"
            ) from exc
        return atomic_write_gzip_bytes(destination, artifact.content).path
    return _atomic_write(destination, artifact.content)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise PreSimulationProjectError(f"Invalid JSON file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PreSimulationProjectError(f"JSON file must contain an object: {path}")
    return payload


@dataclass(frozen=True, slots=True)
class BuilderPaths:
    project_dir: Path
    subsystem: str
    builder_dir: Path
    input_dir: Path
    output_dir: Path
    diagnostics_dir: Path
    subsystem_file: Path
    checkpoint_file: Path
    publication_file: Path

    @property
    def runs_dir(self) -> Path:
        return self.builder_dir / "runs"

    @property
    def order_batches_dir(self) -> Path:
        return self.builder_dir / "order_batches"


@dataclass(frozen=True, slots=True)
class ArtifactInput:
    """One fixed publication artifact."""

    relative_path: str
    artifact_type: str
    content: bytes | None = None
    source_path: Path | None = None

    @classmethod
    def json(
        cls,
        relative_path: str,
        payload: Any,
        *,
        artifact_type: str = "json",
    ) -> "ArtifactInput":
        return cls(
            relative_path=_relative_path(relative_path),
            artifact_type=_required_text(artifact_type, label="artifact type"),
            content=_json_bytes(payload),
        )

    @classmethod
    def text(
        cls,
        relative_path: str,
        content: str,
        *,
        artifact_type: str,
    ) -> "ArtifactInput":
        return cls(
            relative_path=_relative_path(relative_path),
            artifact_type=_required_text(artifact_type, label="artifact type"),
            content=str(content).encode("utf-8"),
        )

    @classmethod
    def file(
        cls,
        relative_path: str,
        source: str | Path,
        *,
        artifact_type: str,
    ) -> "ArtifactInput":
        return cls(
            relative_path=_relative_path(relative_path),
            artifact_type=_required_text(artifact_type, label="artifact type"),
            source_path=Path(source),
        )


@dataclass(frozen=True, slots=True)
class ProjectRecord:
    project_id: str
    name: str
    created_at: str
    updated_at: str
    trashed: bool = False
    execution_lock: dict[str, Any] | None = None

    @property
    def directory_name(self) -> str:
        return f"project_{self.project_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project_id": self.project_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "trashed": self.trashed,
            "execution_lock": _json_copy(
                self.execution_lock, label="execution lock"
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProjectRecord":
        if payload.get("schema_version") != PROJECT_SCHEMA_VERSION:
            raise PreSimulationProjectError("Unsupported project schema")
        lock = payload.get("execution_lock")
        if lock is not None and not isinstance(lock, Mapping):
            raise PreSimulationProjectError("Project execution_lock must be an object or null")
        return cls(
            project_id=_project_id(payload.get("project_id")),
            name=_required_text(payload.get("name"), label="project name"),
            created_at=_required_text(payload.get("created_at"), label="created_at"),
            updated_at=_required_text(payload.get("updated_at"), label="updated_at"),
            trashed=bool(payload.get("trashed", False)),
            execution_lock=(
                _json_copy(dict(lock), label="execution lock")
                if lock is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class PublicationRecord:
    project_id: str
    builder_id: str
    subsystem: str
    revision: int
    status: str
    published_at: str
    source: dict[str, Any] | None
    artifacts: dict[str, dict[str, str]]
    summary: dict[str, Any]
    publication_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PUBLICATION_SCHEMA_VERSION,
            "project_id": self.project_id,
            "builder_id": self.builder_id,
            "subsystem": self.subsystem,
            "revision": self.revision,
            "status": self.status,
            "published_at": self.published_at,
            "source": _json_copy(self.source, label="publication source"),
            "artifacts": _json_copy(self.artifacts, label="publication artifacts"),
            "summary": _json_copy(self.summary, label="publication summary"),
            "publication_fingerprint": self.publication_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PublicationRecord":
        if payload.get("schema_version") != PUBLICATION_SCHEMA_VERSION:
            raise PreSimulationProjectError("Unsupported publication schema")
        project_id = _project_id(payload.get("project_id"))
        builder_id = _project_id(payload.get("builder_id"))
        if builder_id != project_id:
            raise PreSimulationProjectError(
                "Publication builder_id must match project_id"
            )
        revision = payload.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise PreSimulationProjectError("Publication revision must be positive")
        if payload.get("status") != "completed":
            raise PreSimulationProjectError("Only completed publications are valid")
        source = payload.get("source")
        if source is not None and not isinstance(source, Mapping):
            raise PreSimulationProjectError("Publication source must be an object or null")
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, Mapping) or not artifacts:
            raise PreSimulationProjectError("Publication requires artifacts")
        normalized_artifacts: dict[str, dict[str, str]] = {}
        for raw_key, raw_reference in artifacts.items():
            key = str(raw_key or "").strip()
            if not SAFE_KEY.fullmatch(key):
                raise PreSimulationProjectError(f"Unsafe artifact key: {raw_key!r}")
            if not isinstance(raw_reference, Mapping):
                raise PreSimulationProjectError(f"Artifact {key} must be an object")
            path = _relative_path(raw_reference.get("path"))
            checksum = str(raw_reference.get("sha256") or "").lower()
            if not SHA256.fullmatch(checksum):
                raise PreSimulationProjectError(
                    f"Artifact {key} has an invalid checksum"
                )
            normalized_artifacts[key] = {
                "path": path,
                "sha256": checksum,
                "artifact_type": _required_text(
                    raw_reference.get("artifact_type"),
                    label=f"artifact {key} type",
                ),
            }
        fingerprint = str(payload.get("publication_fingerprint") or "").lower()
        if not SHA256.fullmatch(fingerprint):
            raise PreSimulationProjectError("Invalid publication fingerprint")
        summary = payload.get("summary", {})
        if not isinstance(summary, Mapping):
            raise PreSimulationProjectError("Publication summary must be an object")
        record = cls(
            project_id=project_id,
            builder_id=builder_id,
            subsystem=_subsystem(payload.get("subsystem")),
            revision=revision,
            status="completed",
            published_at=_required_text(
                payload.get("published_at"), label="published_at"
            ),
            source=(
                _json_copy(dict(source), label="publication source")
                if source is not None
                else None
            ),
            artifacts=normalized_artifacts,
            summary=_json_copy(dict(summary), label="publication summary"),
            publication_fingerprint=fingerprint,
        )
        body = record.to_dict()
        body.pop("publication_fingerprint")
        if _fingerprint(body) != fingerprint:
            raise PreSimulationProjectError("Publication fingerprint mismatch")
        return record


@dataclass(frozen=True, slots=True)
class SubsystemCheckpoint:
    project_id: str
    builder_id: str
    subsystem: str
    status: str
    phase: str
    resumable: bool
    input_fingerprint: str | None
    publication_fingerprint: str | None
    started_at: str | None
    updated_at: str
    last_error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "project_id": self.project_id,
            "builder_id": self.builder_id,
            "subsystem": self.subsystem,
            "status": self.status,
            "phase": self.phase,
            "resumable": self.resumable,
            "input_fingerprint": self.input_fingerprint,
            "publication_fingerprint": self.publication_fingerprint,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SubsystemCheckpoint":
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise PreSimulationProjectError("Unsupported subsystem checkpoint schema")
        project_id = _project_id(payload.get("project_id"))
        builder_id = _project_id(payload.get("builder_id"))
        if project_id != builder_id:
            raise PreSimulationProjectError(
                "Checkpoint builder_id must match project_id"
            )
        status = str(payload.get("status") or "").strip()
        if status not in CHECKPOINT_STATUSES:
            raise PreSimulationProjectError(f"Invalid checkpoint status: {status}")
        for key in ("input_fingerprint", "publication_fingerprint"):
            value = payload.get(key)
            if value is not None and not SHA256.fullmatch(str(value).lower()):
                raise PreSimulationProjectError(f"Invalid {key}")
        return cls(
            project_id=project_id,
            builder_id=builder_id,
            subsystem=_subsystem(payload.get("subsystem")),
            status=status,
            phase=_required_text(payload.get("phase"), label="checkpoint phase"),
            resumable=bool(payload.get("resumable", False)),
            input_fingerprint=(
                str(payload["input_fingerprint"]).lower()
                if payload.get("input_fingerprint") is not None
                else None
            ),
            publication_fingerprint=(
                str(payload["publication_fingerprint"]).lower()
                if payload.get("publication_fingerprint") is not None
                else None
            ),
            started_at=(
                str(payload["started_at"])
                if payload.get("started_at") is not None
                else None
            ),
            updated_at=_required_text(payload.get("updated_at"), label="updated_at"),
            last_error=(
                str(payload["last_error"])
                if payload.get("last_error") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class SourceResolution:
    subsystem: str
    publication: PublicationRecord
    manifest_path: Path
    pathways_included: bool
    warning: str | None = None


class PreSimulationProjectStore:
    """Filesystem-backed owner of unified pre-simulation projects."""

    def __init__(self, root_dir: str | Path | None = None):
        configured = str(os.environ.get(PROJECT_ROOT_ENV, "") or "").strip()
        self.root_dir = Path(
            root_dir
            or (
                Path(configured).expanduser()
                if configured
                else Path(__file__).resolve().parents[3]
                / "pre_simulation_projects"
            )
        ).resolve()
        self.trash_dir = self.root_dir / ".trash"
        self.project_locks_dir = self.root_dir / ".locks"
        self.registry_file = self.root_dir / "registry.json"
        self._lock = threading.RLock()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        self.project_locks_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _project_guard(self, project_id: str):
        """Serialize project ownership mutations across threads and processes."""
        project_id = _project_id(project_id)
        with self._lock:
            with FileLock(str(self.project_locks_dir / f"project_{project_id}.lock")):
                yield

    def ensure_default_project(self) -> ProjectRecord:
        with self._lock:
            try:
                return self.load_project("1")
            except FileNotFoundError:
                return self._create_project_with_id("1", "Project 1")

    def create_project(self, name: str | None = None) -> ProjectRecord:
        with self._lock:
            used = [
                int(record.project_id)
                for record in self.list_projects(include_trashed=True)
            ]
            registry_next = 1
            if self.registry_file.is_file():
                registry = _read_json(self.registry_file)
                if registry.get("schema_version") == REGISTRY_SCHEMA_VERSION:
                    registry_next = int(registry.get("next_project_id", 1))
            next_id = max([registry_next, *(value + 1 for value in used)], default=1)
            return self._create_project_with_id(
                str(next_id), name or f"Project {next_id}"
            )

    def _create_project_with_id(self, project_id: str, name: str) -> ProjectRecord:
        project_id = _project_id(project_id)
        now = utc_now_iso()
        record = ProjectRecord(
            project_id=project_id,
            name=_required_text(name, label="project name"),
            created_at=now,
            updated_at=now,
        )
        directory = self.project_dir(project_id)
        directory.mkdir(parents=True, exist_ok=False)
        try:
            self._write_project(record)
            for subsystem in SUBSYSTEMS:
                self._ensure_builder_layout(project_id, subsystem)
            _atomic_write(
                self.registry_file,
                _json_bytes(
                    {
                        "schema_version": REGISTRY_SCHEMA_VERSION,
                        "next_project_id": int(project_id) + 1,
                    }
                ),
            )
            self.append_event(
                project_id,
                event="project_created",
                details={"name": record.name},
            )
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return self.load_project(project_id)

    def list_projects(self, *, include_trashed: bool = False) -> list[ProjectRecord]:
        records: list[ProjectRecord] = []
        parents = [self.root_dir]
        if include_trashed:
            parents.append(self.trash_dir)
        for parent in parents:
            for directory in parent.glob("project_*"):
                if not directory.is_dir():
                    continue
                try:
                    record = ProjectRecord.from_dict(
                        _read_json(directory / "project.json")
                    )
                except (OSError, ValueError, PreSimulationProjectError):
                    continue
                if include_trashed or not record.trashed:
                    records.append(record)
        return sorted(records, key=lambda item: int(item.project_id))

    def project_dir(self, project_id: str, *, trashed: bool = False) -> Path:
        project_id = _project_id(project_id)
        parent = self.trash_dir if trashed else self.root_dir
        return parent / f"project_{project_id}"

    def load_project(
        self, project_id: str, *, trashed: bool = False
    ) -> ProjectRecord:
        path = self.project_dir(project_id, trashed=trashed) / "project.json"
        record = ProjectRecord.from_dict(_read_json(path))
        if record.trashed != bool(trashed):
            raise PreSimulationProjectError("Project trash state mismatch")
        return record

    def _write_project(self, record: ProjectRecord, *, trashed: bool | None = None) -> None:
        target_trashed = record.trashed if trashed is None else bool(trashed)
        _atomic_write(
            self.project_dir(record.project_id, trashed=target_trashed)
            / "project.json",
            _json_bytes(record.to_dict()),
        )

    def rename_project(self, project_id: str, name: str) -> ProjectRecord:
        with self._project_guard(project_id):
            current = self.load_project(project_id)
            if current.execution_lock:
                raise PreSimulationProjectError(
                    "Cannot rename a project while a subsystem is running"
                )
            updated = ProjectRecord(
                project_id=current.project_id,
                name=_required_text(name, label="project name"),
                created_at=current.created_at,
                updated_at=utc_now_iso(),
                execution_lock=current.execution_lock,
            )
            self._write_project(updated)
            self.append_event(
                project_id, event="project_renamed", details={"name": updated.name}
            )
            return updated

    def trash_project(self, project_id: str) -> None:
        with self._project_guard(project_id):
            project_id = _project_id(project_id)
            if project_id == "1":
                raise PreSimulationProjectError(
                    "Project 1 is the durable fallback and cannot be trashed"
                )
            record = self.load_project(project_id)
            if record.execution_lock:
                raise PreSimulationProjectError(
                    "Cannot trash a project while a subsystem is running"
                )
            # Independent activities do not block builders, navigation, or
            # rename.  Destructive project moves must nevertheless fail closed
            # while a worker is live or its liveness cannot be verified.
            from .activity_lease import blocking_project_activity_leases

            activity_blockers = blocking_project_activity_leases(
                self.project_dir(project_id)
            )
            if activity_blockers:
                kinds = ", ".join(
                    sorted({item["kind"] for item in activity_blockers})
                )
                raise PreSimulationProjectError(
                    "Cannot trash a project while independent activity is "
                    f"running or unverifiable: {kinds}"
                )
            source = self.project_dir(project_id)
            destination = self.project_dir(project_id, trashed=True)
            if destination.exists():
                raise PreSimulationProjectError("Project already exists in trash")
            os.replace(source, destination)
            trashed_record = ProjectRecord(
                project_id=record.project_id,
                name=record.name,
                created_at=record.created_at,
                updated_at=utc_now_iso(),
                trashed=True,
            )
            self._write_project(trashed_record, trashed=True)

    def restore_project(self, project_id: str) -> ProjectRecord:
        with self._project_guard(project_id):
            record = self.load_project(project_id, trashed=True)
            source = self.project_dir(project_id, trashed=True)
            destination = self.project_dir(project_id)
            if destination.exists():
                raise PreSimulationProjectError("Active project directory exists")
            os.replace(source, destination)
            restored = ProjectRecord(
                project_id=record.project_id,
                name=record.name,
                created_at=record.created_at,
                updated_at=utc_now_iso(),
            )
            self._write_project(restored)
            self.append_event(
                project_id, event="project_restored", details={"name": record.name}
            )
            return restored

    def purge_project(self, project_id: str) -> None:
        project_id = _project_id(project_id)
        if project_id == "1":
            raise PreSimulationProjectError("Project 1 cannot be deleted")
        with self._project_guard(project_id):
            self.load_project(project_id, trashed=True)
            shutil.rmtree(self.project_dir(project_id, trashed=True))

    def builder_paths(self, project_id: str, subsystem: str) -> BuilderPaths:
        project_id = _project_id(project_id)
        subsystem = _subsystem(subsystem)
        project_dir = self.project_dir(project_id)
        builder_dir = project_dir / f"{subsystem}_{project_id}"
        return BuilderPaths(
            project_dir=project_dir,
            subsystem=subsystem,
            builder_dir=builder_dir,
            input_dir=builder_dir / "input",
            output_dir=builder_dir / "output",
            diagnostics_dir=builder_dir / "diagnostics",
            subsystem_file=builder_dir / "subsystem.json",
            checkpoint_file=builder_dir / "checkpoint.json",
            publication_file=builder_dir / "publication.json",
        )

    def _ensure_builder_layout(self, project_id: str, subsystem: str) -> BuilderPaths:
        paths = self.builder_paths(project_id, subsystem)
        for directory in (
            paths.input_dir,
            paths.output_dir,
            paths.diagnostics_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        if subsystem == "pathway_builder":
            paths.runs_dir.mkdir(parents=True, exist_ok=True)
            paths.order_batches_dir.mkdir(parents=True, exist_ok=True)
        if not paths.subsystem_file.is_file():
            _atomic_write(
                paths.subsystem_file,
                _json_bytes(
                    {
                        "schema_version": SUBSYSTEM_SCHEMA_VERSION,
                        "project_id": _project_id(project_id),
                        "builder_id": _project_id(project_id),
                        "subsystem": subsystem,
                        "current_run_id": None,
                        "status": "pending",
                        "phase": "not_started",
                        "updated_at": utc_now_iso(),
                    }
                ),
            )
        if not paths.checkpoint_file.is_file():
            initial_checkpoint = SubsystemCheckpoint(
                project_id=_project_id(project_id),
                builder_id=_project_id(project_id),
                subsystem=subsystem,
                status="pending",
                phase="not_started",
                resumable=False,
                input_fingerprint=None,
                publication_fingerprint=None,
                started_at=None,
                updated_at=utc_now_iso(),
                last_error=None,
            )
            _atomic_write(
                paths.checkpoint_file,
                _json_bytes(initial_checkpoint.to_dict()),
            )
        return paths

    def read_subsystem(self, project_id: str, subsystem: str) -> dict[str, Any]:
        return _read_json(
            self._ensure_builder_layout(project_id, subsystem).subsystem_file
        )

    def write_subsystem(
        self,
        project_id: str,
        subsystem: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        paths = self._ensure_builder_layout(project_id, subsystem)
        payload = self.read_subsystem(project_id, subsystem)
        payload.update(_json_copy(dict(updates), label="subsystem updates"))
        payload.update(
            {
                "schema_version": SUBSYSTEM_SCHEMA_VERSION,
                "project_id": _project_id(project_id),
                "builder_id": _project_id(project_id),
                "subsystem": _subsystem(subsystem),
                "updated_at": utc_now_iso(),
            }
        )
        _atomic_write(paths.subsystem_file, _json_bytes(payload))
        return payload

    def publish(
        self,
        project_id: str,
        subsystem: str,
        artifacts: Mapping[str, ArtifactInput],
        *,
        source: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
    ) -> PublicationRecord:
        """Stage outputs on disk and commit the publication record last."""
        with self._project_guard(project_id):
            paths = self._ensure_builder_layout(project_id, subsystem)
            if not artifacts:
                raise PreSimulationProjectError("Publication requires artifacts")
            previous = self.load_publication(
                project_id, subsystem, required=False, validate_artifacts=False
            )
            references: dict[str, dict[str, str]] = {}
            normalized_inputs: list[tuple[str, str, ArtifactInput]] = []
            seen_paths: set[str] = set()
            for raw_key, artifact in artifacts.items():
                key = str(raw_key or "").strip()
                if not SAFE_KEY.fullmatch(key):
                    raise PreSimulationProjectError(f"Unsafe artifact key: {raw_key!r}")
                if not isinstance(artifact, ArtifactInput):
                    raise PreSimulationProjectError(
                        f"Artifact {key} must be an ArtifactInput"
                    )
                logical_relative = _relative_path(artifact.relative_path)
                if not logical_relative.startswith("output/"):
                    raise PreSimulationProjectError(
                        f"Published artifact {key} must be under output/"
                    )
                if (artifact.content is None) == (artifact.source_path is None):
                    raise PreSimulationProjectError(
                        f"Artifact {key} must have exactly one content source"
                    )
                relative = (
                    logical_relative + ".gz"
                    if logical_relative.endswith(".json")
                    else logical_relative
                )
                if relative in seen_paths:
                    raise PreSimulationProjectError(
                        f"Duplicate publication path: {relative}"
                    )
                seen_paths.add(relative)
                normalized_inputs.append((key, relative, artifact))

            stage_root = paths.builder_dir / f".publication-stage-{uuid4().hex}"
            backup_root = paths.builder_dir / f".publication-backup-{uuid4().hex}"
            staged_paths: list[tuple[Path, Path]] = []
            backups: dict[Path, Path | None] = {}
            stage_root.mkdir(parents=True, exist_ok=False)
            try:
                for key, relative, artifact in normalized_inputs:
                    staged = _stage_publication_artifact(
                        stage_root / relative, artifact
                    )
                    staged_paths.append((staged, paths.builder_dir / relative))
                    references[key] = {
                        "path": relative,
                        "sha256": sha256_path(staged),
                        "artifact_type": _required_text(
                            artifact.artifact_type,
                            label=f"artifact {key} type",
                        ),
                    }

                body = {
                    "schema_version": PUBLICATION_SCHEMA_VERSION,
                    "project_id": _project_id(project_id),
                    "builder_id": _project_id(project_id),
                    "subsystem": _subsystem(subsystem),
                    "revision": (previous.revision + 1 if previous else 1),
                    "status": "completed",
                    "published_at": utc_now_iso(),
                    "source": (
                        _non_secret_metadata(dict(source))
                        if source is not None
                        else None
                    ),
                    "artifacts": references,
                    "summary": _non_secret_metadata(dict(summary or {})),
                }
                body["publication_fingerprint"] = _fingerprint(body)
                publication = PublicationRecord.from_dict(body)

                targets: list[Path] = [target for _staged, target in staged_paths]
                for _staged, target in staged_paths:
                    if target.name.endswith(".json.gz"):
                        legacy = Path(str(target)[:-3])
                        if legacy not in targets:
                            targets.append(legacy)
                targets.append(paths.publication_file)

                backup_root.mkdir(parents=True, exist_ok=False)
                for index, target in enumerate(targets):
                    if target.is_file():
                        backup = backup_root / f"{index:04d}.bak"
                        _atomic_copy(target, backup)
                        backups[target] = backup
                    else:
                        backups[target] = None

                for staged, destination in staged_paths:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, destination)
                    if destination.name.endswith(".json.gz"):
                        Path(str(destination)[:-3]).unlink(missing_ok=True)
                _atomic_write(paths.publication_file, _json_bytes(body))
            except Exception:
                for target, backup in backups.items():
                    try:
                        if backup is None:
                            target.unlink(missing_ok=True)
                        else:
                            _atomic_copy(backup, target)
                    except OSError:
                        pass
                raise
            finally:
                shutil.rmtree(stage_root, ignore_errors=True)
                shutil.rmtree(backup_root, ignore_errors=True)

            # Publication is already committed.  These projections aid the UI
            # but cannot invalidate an otherwise readable publication.
            try:
                self.write_subsystem(
                    project_id,
                    subsystem,
                    {
                        "status": "completed",
                        "phase": "published",
                        "publication_revision": publication.revision,
                        "publication_fingerprint": (
                            publication.publication_fingerprint
                        ),
                    },
                )
                self.append_event(
                    project_id,
                    event="subsystem_published",
                    details={
                        "subsystem": subsystem,
                        "revision": publication.revision,
                        "publication_fingerprint": (
                            publication.publication_fingerprint
                        ),
                    },
                )
            except (OSError, ValueError, RuntimeError):
                pass
            return publication

    def load_publication(
        self,
        project_id: str,
        subsystem: str,
        *,
        required: bool = True,
        validate_artifacts: bool = True,
    ) -> PublicationRecord | None:
        paths = self._ensure_builder_layout(project_id, subsystem)
        if not paths.publication_file.is_file():
            if required:
                raise FileNotFoundError(
                    f"No {subsystem} publication exists in project {project_id}"
                )
            return None
        record = PublicationRecord.from_dict(_read_json(paths.publication_file))
        if record.project_id != _project_id(project_id):
            raise PreSimulationProjectError("Publication project mismatch")
        if record.subsystem != _subsystem(subsystem):
            raise PreSimulationProjectError("Publication subsystem mismatch")
        if validate_artifacts:
            for key, reference in record.artifacts.items():
                logical_path = paths.builder_dir / reference["path"]
                try:
                    path = (
                        resolve_json_path(logical_path)
                        if logical_path.name.endswith((".json", ".json.gz"))
                        else logical_path
                    )
                except FileNotFoundError:
                    raise PreSimulationProjectError(
                        f"Publication artifact is missing: {key}"
                    )
                if not path.is_file():
                    raise PreSimulationProjectError(
                        f"Publication artifact is missing: {key}"
                    )
                actual_checksum = (
                    sha256_uncompressed_path(path)
                    if logical_path.suffix == ".json" and path.name.endswith(".gz")
                    else sha256_path(path)
                )
                if actual_checksum != reference["sha256"]:
                    raise PreSimulationProjectError(
                        f"Publication artifact checksum mismatch: {key}"
                    )
        return record

    def publication_artifact_path(
        self,
        project_id: str,
        subsystem: str,
        artifact_key: str,
    ) -> Path:
        publication = self.load_publication(project_id, subsystem)
        assert publication is not None
        try:
            reference = publication.artifacts[artifact_key]
        except KeyError as exc:
            raise PreSimulationProjectError(
                f"Publication has no artifact {artifact_key!r}"
            ) from exc
        logical_path = (
            self.builder_paths(project_id, subsystem).builder_dir / reference["path"]
        )
        if logical_path.name.endswith((".json", ".json.gz")):
            return resolve_json_path(logical_path)
        return logical_path

    def write_input_json(
        self,
        project_id: str,
        subsystem: str,
        filename: str,
        payload: Any,
    ) -> Path:
        clean_name = Path(filename).name
        if clean_name != filename or not clean_name.endswith(".json"):
            raise PreSimulationProjectError("Input filename must be a safe JSON filename")
        path = self._ensure_builder_layout(project_id, subsystem).input_dir / clean_name
        _atomic_write(path, _json_bytes(payload))
        return path

    def write_input_bytes(
        self,
        project_id: str,
        subsystem: str,
        filename: str,
        content: bytes,
    ) -> Path:
        clean_name = Path(filename).name
        if clean_name != filename or not clean_name:
            raise PreSimulationProjectError("Input filename must be safe")
        path = self._ensure_builder_layout(project_id, subsystem).input_dir / clean_name
        _atomic_write(path, bytes(content))
        return path

    def read_checkpoint(
        self, project_id: str, subsystem: str
    ) -> SubsystemCheckpoint | None:
        path = self._ensure_builder_layout(project_id, subsystem).checkpoint_file
        if not path.is_file():
            return None
        return SubsystemCheckpoint.from_dict(_read_json(path))

    def write_checkpoint(
        self,
        project_id: str,
        subsystem: str,
        *,
        status: str,
        phase: str,
        resumable: bool = False,
        input_fingerprint: str | None = None,
        publication_fingerprint: str | None = None,
        last_error: str | None = None,
        started_at: str | None = None,
    ) -> SubsystemCheckpoint:
        status = str(status or "").strip()
        if status not in CHECKPOINT_STATUSES:
            raise PreSimulationProjectError(f"Invalid checkpoint status: {status}")
        prior = self.read_checkpoint(project_id, subsystem)
        now = utc_now_iso()
        checkpoint = SubsystemCheckpoint(
            project_id=_project_id(project_id),
            builder_id=_project_id(project_id),
            subsystem=_subsystem(subsystem),
            status=status,
            phase=_required_text(phase, label="checkpoint phase"),
            resumable=bool(resumable),
            input_fingerprint=(
                input_fingerprint
                if input_fingerprint is not None
                else (prior.input_fingerprint if prior else None)
            ),
            publication_fingerprint=(
                publication_fingerprint
                if publication_fingerprint is not None
                else (prior.publication_fingerprint if prior else None)
            ),
            started_at=(
                started_at
                or (prior.started_at if prior and prior.status == "running" else None)
                or (now if status == "running" else None)
            ),
            updated_at=now,
            last_error=(
                (
                    "[redacted sensitive error]"
                    if SENSITIVE_KEY.search(str(last_error))
                    else str(last_error)[:2000]
                )
                if last_error
                else None
            ),
        )
        # Re-validate fingerprints through the public parser before writing.
        SubsystemCheckpoint.from_dict(checkpoint.to_dict())
        paths = self._ensure_builder_layout(project_id, subsystem)
        _atomic_write(paths.checkpoint_file, _json_bytes(checkpoint.to_dict()))
        self.write_subsystem(
            project_id,
            subsystem,
            {"status": status, "phase": checkpoint.phase},
        )
        return checkpoint

    def acquire_execution(
        self,
        project_id: str,
        subsystem: str,
        *,
        owner: str = "streamlit",
        run_id: str | None = None,
        worker_instance_id: str | None = None,
        token: str | None = None,
        input_fingerprint: str | None = None,
    ) -> str:
        owner = str(owner or "").strip()
        if owner not in {"streamlit", "headless"}:
            raise PreSimulationProjectError("Execution owner must be streamlit or headless")
        if owner == "headless" and (not run_id or not worker_instance_id):
            raise PreSimulationProjectError(
                "Headless execution requires run_id and worker_instance_id"
            )
        with self._project_guard(project_id):
            record = self.load_project(project_id)
            if record.execution_lock:
                raise PreSimulationProjectError(
                    "Another subsystem is already running in this project"
                )
            token = str(token or uuid4())
            lock = {
                "subsystem": _subsystem(subsystem),
                "token": token,
                "owner": owner,
                "run_id": str(run_id) if run_id is not None else None,
                "worker_instance_id": (
                    str(worker_instance_id)
                    if worker_instance_id is not None
                    else None
                ),
                "phase": "launching" if owner == "headless" else "running",
                "pid": None,
                "process_create_time": None,
                "host_boot_time": None,
                "started_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
            }
            updated = ProjectRecord(
                project_id=record.project_id,
                name=record.name,
                created_at=record.created_at,
                updated_at=utc_now_iso(),
                execution_lock=lock,
            )
            self._write_project(updated)
            self.write_checkpoint(
                project_id,
                subsystem,
                status="running",
                phase=lock["phase"],
                resumable=(subsystem == "pathway_builder"),
                input_fingerprint=input_fingerprint,
                started_at=lock["started_at"],
            )
            return token

    def attach_worker(
        self,
        project_id: str,
        *,
        token: str,
        run_id: str,
        worker_instance_id: str,
        pid: int,
        process_create_time: float,
        host_boot_time: float,
    ) -> None:
        with self._project_guard(project_id):
            record = self.load_project(project_id)
            lock = record.execution_lock
            if not lock or lock.get("token") != token:
                raise PreSimulationProjectError("Execution lock token mismatch")
            if lock.get("owner") != "headless":
                raise PreSimulationProjectError("Execution is not headless-owned")
            if (
                lock.get("run_id") != str(run_id)
                or lock.get("worker_instance_id") != str(worker_instance_id)
            ):
                raise PreSimulationProjectError("Worker execution identity mismatch")
            attached = dict(lock)
            attached.update(
                {
                    "phase": (
                        str(lock.get("phase") or "starting")
                        if lock.get("phase") not in {None, "launching"}
                        else "starting"
                    ),
                    "pid": int(pid),
                    "process_create_time": float(process_create_time),
                    "host_boot_time": float(host_boot_time),
                    "updated_at": utc_now_iso(),
                }
            )
            self._write_project(
                ProjectRecord(
                    project_id=record.project_id,
                    name=record.name,
                    created_at=record.created_at,
                    updated_at=utc_now_iso(),
                    execution_lock=attached,
                )
            )
            self.write_checkpoint(
                project_id,
                _subsystem(lock.get("subsystem")),
                status="running",
                phase=str(attached["phase"]),
                resumable=False,
            )

    def update_execution_phase(
        self,
        project_id: str,
        *,
        token: str,
        run_id: str,
        worker_instance_id: str,
        phase: str,
    ) -> None:
        """Advance a headless-owned project lock after identity verification."""
        normalized_phase = _required_text(phase, label="execution phase")
        with self._project_guard(project_id):
            record = self.load_project(project_id)
            lock = record.execution_lock
            if not lock or lock.get("token") != str(token):
                raise PreSimulationProjectError("Execution lock token mismatch")
            if lock.get("owner") != "headless":
                raise PreSimulationProjectError("Execution is not headless-owned")
            if (
                lock.get("run_id") != str(run_id)
                or lock.get("worker_instance_id") != str(worker_instance_id)
            ):
                raise PreSimulationProjectError("Worker execution identity mismatch")
            updated_lock = dict(lock)
            updated_lock.update(
                {"phase": normalized_phase, "updated_at": utc_now_iso()}
            )
            self._write_project(
                ProjectRecord(
                    project_id=record.project_id,
                    name=record.name,
                    created_at=record.created_at,
                    updated_at=utc_now_iso(),
                    execution_lock=updated_lock,
                )
            )
            self.write_checkpoint(
                project_id,
                _subsystem(lock.get("subsystem")),
                status="running",
                phase=normalized_phase,
                resumable=False,
            )

    def release_execution(
        self,
        project_id: str,
        token: str,
        *,
        run_id: str | None = None,
        worker_instance_id: str | None = None,
        status: str,
        phase: str,
        last_error: str | None = None,
        resumable: bool = False,
        publication_fingerprint: str | None = None,
    ) -> None:
        with self._project_guard(project_id):
            record = self.load_project(project_id)
            lock = record.execution_lock
            if not lock or lock.get("token") != token:
                raise PreSimulationProjectError("Execution lock token mismatch")
            if run_id is not None and lock.get("run_id") != str(run_id):
                raise PreSimulationProjectError("Execution run identity mismatch")
            if (
                worker_instance_id is not None
                and lock.get("worker_instance_id") != str(worker_instance_id)
            ):
                raise PreSimulationProjectError("Execution worker identity mismatch")
            subsystem = _subsystem(lock.get("subsystem"))
            if publication_fingerprint is None and status == "completed":
                publication = self.load_publication(
                    project_id,
                    subsystem,
                    required=False,
                    validate_artifacts=True,
                )
                if publication is not None:
                    publication_fingerprint = (
                        publication.publication_fingerprint
                    )
            self.write_checkpoint(
                project_id,
                subsystem,
                status=status,
                phase=phase,
                last_error=last_error,
                resumable=resumable,
                publication_fingerprint=publication_fingerprint,
            )
            updated = ProjectRecord(
                project_id=record.project_id,
                name=record.name,
                created_at=record.created_at,
                updated_at=utc_now_iso(),
                execution_lock=None,
            )
            self._write_project(updated)

    def recover_abandoned_execution(
        self,
        project_id: str,
        *,
        live_token: str | None,
    ) -> ProjectRecord:
        with self._project_guard(project_id):
            record = self.load_project(project_id)
            lock = record.execution_lock
            if not lock or (live_token and lock.get("token") == live_token):
                return record
            if lock.get("owner") == "headless":
                # A browser/session token never owns a detached worker.  Only
                # identity-aware Profile reconciliation may clear this lock.
                return record
            subsystem = _subsystem(lock.get("subsystem"))
            checkpoint = self.read_checkpoint(project_id, subsystem)
            resumable = bool(
                subsystem == "pathway_builder"
                and checkpoint is not None
                and checkpoint.resumable
            )
            self.write_checkpoint(
                project_id,
                subsystem,
                status="interrupted",
                phase="interrupted",
                resumable=resumable,
                last_error="The application session ended while this subsystem was running.",
            )
            updated = ProjectRecord(
                project_id=record.project_id,
                name=record.name,
                created_at=record.created_at,
                updated_at=utc_now_iso(),
                execution_lock=None,
            )
            self._write_project(updated)
            return updated

    def resolve_network_source(self, project_id: str) -> SourceResolution:
        profile = self.load_publication(
            project_id, "profile_builder", required=False
        )
        pathway = self.load_publication(
            project_id, "pathway_builder", required=False
        )
        if pathway is not None:
            source_fingerprint = str(
                (pathway.source or {}).get("publication_fingerprint") or ""
            )
            if profile is not None and source_fingerprint == profile.publication_fingerprint:
                return SourceResolution(
                    subsystem="pathway_builder",
                    publication=pathway,
                    manifest_path=self.publication_artifact_path(
                        project_id,
                        "pathway_builder",
                        "agent_grounding_manifest",
                    ),
                    pathways_included=True,
                )
            warning = (
                "The previous Pathway publication was built from an older Profile "
                "publication, so current Profile data will be used without pathways."
            )
        else:
            warning = None
        if profile is None:
            raise FileNotFoundError(
                f"Project {project_id} has no Profile or current Pathway publication"
            )
        return SourceResolution(
            subsystem="profile_builder",
            publication=profile,
            manifest_path=self.publication_artifact_path(
                project_id,
                "profile_builder",
                "agent_grounding_manifest",
            ),
            pathways_included=False,
            warning=warning,
        )

    def resolve_pathway_source(self, project_id: str) -> SourceResolution:
        profile = self.load_publication(project_id, "profile_builder")
        assert profile is not None
        return SourceResolution(
            subsystem="profile_builder",
            publication=profile,
            manifest_path=self.publication_artifact_path(
                project_id,
                "profile_builder",
                "agent_grounding_manifest",
            ),
            pathways_included=False,
        )

    def append_event(
        self,
        project_id: str,
        *,
        event: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        event_name = str(event or "").strip()
        if not SAFE_KEY.fullmatch(event_name):
            raise PreSimulationProjectError(f"Unsafe project event: {event!r}")
        payload = {
            "timestamp": utc_now_iso(),
            "project_id": _project_id(project_id),
            "event": event_name,
            "details": _non_secret_metadata(dict(details or {})),
        }
        path = self.project_dir(project_id) / "project_events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


__all__ = [
    "ArtifactInput",
    "BuilderPaths",
    "CHECKPOINT_SCHEMA_VERSION",
    "PROJECT_ROOT_ENV",
    "PROJECT_SCHEMA_VERSION",
    "PUBLICATION_SCHEMA_VERSION",
    "PreSimulationProjectError",
    "PreSimulationProjectStore",
    "ProjectRecord",
    "PublicationRecord",
    "SourceResolution",
    "SubsystemCheckpoint",
    "sha256_path",
    "utc_now_iso",
]
