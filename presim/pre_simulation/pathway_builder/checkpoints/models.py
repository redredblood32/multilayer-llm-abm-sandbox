"""Durable project and checkpoint storage for the memory-pathway application."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Any, Mapping
from uuid import uuid4

from shared_json_io import (
    atomic_write_json,
    atomic_write_json_gzip,
    load_json,
    resolve_json_path,
    sha256_path,
    sha256_uncompressed_path,
)

from .paths import RunPaths


PROJECT_ROOT_ENV = "MEMORY_PATHWAY_PROJECT_ROOT"
PROJECT_SCHEMA_VERSION = "memory_pathway_project.v1"
RUN_SCHEMA_VERSION = "memory_pathway_run.v1"
ARTIFACT_SCHEMA_VERSION = "memory_pathway_artifact.v1"
STATE_SCHEMA_VERSION = "memory_pathway_run_state.v1"
CHECKPOINT_SCHEMA_VERSION = "memory_pathway_checkpoint.v1"

SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_ARTIFACT_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ProjectStatus(str, Enum):
    DRAFT = "draft"
    RUNNING = "running"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    COMPLETED = "completed"


RUN_STATUSES = {status.value for status in ProjectStatus if status != ProjectStatus.DRAFT}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_text(payload: Any) -> str:
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Payload is not valid JSON data: {exc}") from exc


def _validated_identifier(value: Any, label: str) -> str:
    clean = str(value or "").strip()
    if not SAFE_IDENTIFIER.fullmatch(clean) or clean in {".", ".."}:
        raise ValueError(f"Unsafe {label}: {value!r}")
    return clean


def _validated_name(value: Any) -> str:
    clean = " ".join(str(value or "").split())
    if not clean:
        raise ValueError("Project name cannot be empty.")
    if len(clean) > 100:
        raise ValueError("Project name must be 100 characters or fewer.")
    return clean


def _validated_phase(value: Any) -> str:
    clean = str(value or "").strip()
    if not clean or not SAFE_IDENTIFIER.fullmatch(clean):
        raise ValueError(f"Unsafe checkpoint phase: {value!r}")
    return clean


def _validated_artifact_key(value: Any) -> str:
    clean = str(value or "").strip()
    if not SAFE_ARTIFACT_KEY.fullmatch(clean):
        raise ValueError(f"Unsafe artifact key: {value!r}")
    return clean


def _validated_relative_path(value: Any) -> str:
    clean = str(value or "").replace("\\", "/").strip()
    path = PurePosixPath(clean)
    if (
        not clean
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Unsafe relative artifact path: {value!r}")
    return path.as_posix()


class AtomicTextFile:
    """Atomically replace one text file and fsync its containing directory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def write(self, text: str) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(str(text))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
            temporary_path = None
            self._sync_parent_directory()
            return self.path
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _sync_parent_directory(self) -> None:
        if os.name != "posix":
            return
        descriptor = None
        try:
            descriptor = os.open(self.path.parent, os.O_RDONLY)
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            if descriptor is not None:
                os.close(descriptor)


class AtomicJsonFile:
    """Read and atomically replace one JSON file."""

    def __init__(self, path: str | Path, *, compressed: bool = False):
        self.path = Path(path)
        self.compressed = bool(compressed or self.path.name.endswith(".gz"))

    def write(self, payload: Any) -> Path:
        stored = (
            atomic_write_json_gzip(self.path, payload)
            if self.compressed
            else atomic_write_json(self.path, payload)
        )
        return stored.path

    def read(self) -> Any:
        return load_json(self.path)


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    path: str
    sha256: str
    artifact_type: str

    def to_dict(self) -> dict[str, str]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "artifact_type": self.artifact_type,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArtifactReference":
        path = _validated_relative_path(payload.get("path"))
        checksum = str(payload.get("sha256") or "").strip().lower()
        if not SHA256_PATTERN.fullmatch(checksum):
            raise ValueError(f"Invalid artifact checksum for {path}.")
        artifact_type = _validated_identifier(
            payload.get("artifact_type"),
            "artifact type",
        )
        return cls(path=path, sha256=checksum, artifact_type=artifact_type)


@dataclass(slots=True)
class ProjectRecord:
    project_id: str
    name: str
    created_at: str
    updated_at: str
    status: ProjectStatus = ProjectStatus.DRAFT
    current_run_id: str | None = None
    has_checkpoint: bool = False
    checkpoint_sequence: int | None = None
    checkpoint_phase: str | None = None
    trashed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project_id": self.project_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": self.status.value,
            "current_run_id": self.current_run_id,
            "has_checkpoint": self.has_checkpoint,
            "checkpoint_sequence": self.checkpoint_sequence,
            "checkpoint_phase": self.checkpoint_phase,
            "trashed": self.trashed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProjectRecord":
        if payload.get("schema_version") != PROJECT_SCHEMA_VERSION:
            raise RuntimeError("Unsupported memory-pathway project schema version.")
        project_id = _validated_identifier(payload.get("project_id"), "project ID")
        run_id = payload.get("current_run_id")
        if run_id is not None:
            run_id = _validated_identifier(run_id, "run ID")
        sequence = payload.get("checkpoint_sequence")
        if sequence is not None:
            sequence = int(sequence)
            if sequence < 0:
                raise ValueError("Checkpoint sequence cannot be negative.")
        phase = payload.get("checkpoint_phase")
        if phase is not None:
            phase = _validated_phase(phase)
        return cls(
            project_id=project_id,
            name=_validated_name(payload.get("name")),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
            status=ProjectStatus(str(payload.get("status") or ProjectStatus.DRAFT.value)),
            current_run_id=run_id,
            has_checkpoint=bool(payload.get("has_checkpoint", False)),
            checkpoint_sequence=sequence,
            checkpoint_phase=phase,
            trashed=bool(payload.get("trashed", False)),
        )


@dataclass(slots=True)
class ProjectManagerState:
    active_project_id: str | None = None
    selected_project_id: str | None = None


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    project_id: str
    run_id: str
    sequence: int
    status: str
    phase: str
    state_file: ArtifactReference
    saved_at: str
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "sequence": self.sequence,
            "status": self.status,
            "phase": self.phase,
            "state_file": self.state_file.to_dict(),
            "saved_at": self.saved_at,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CheckpointRecord":
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise RuntimeError("Unsupported memory-pathway checkpoint schema version.")
        sequence = int(payload.get("sequence", -1))
        if sequence < 0:
            raise ValueError("Checkpoint sequence cannot be negative.")
        status = str(payload.get("status") or "")
        if status not in RUN_STATUSES:
            raise ValueError(f"Unsupported checkpoint status: {status!r}")
        return cls(
            project_id=_validated_identifier(payload.get("project_id"), "project ID"),
            run_id=_validated_identifier(payload.get("run_id"), "run ID"),
            sequence=sequence,
            status=status,
            phase=_validated_phase(payload.get("phase")),
            state_file=ArtifactReference.from_dict(dict(payload.get("state_file") or {})),
            saved_at=str(payload.get("saved_at") or ""),
            last_error=(
                str(payload.get("last_error"))
                if payload.get("last_error") is not None
                else None
            ),
        )


class CheckpointStore:
    """Write immutable checkpoints and recover the newest valid one."""

    def __init__(self, run_dir: str | Path, project_id: str, run_id: str):
        self.paths = RunPaths(run_dir)
        self.run_dir = self.paths.run_dir
        self.project_id = _validated_identifier(project_id, "project ID")
        self.run_id = _validated_identifier(run_id, "run ID")
        self.checkpoints_dir = self.paths.checkpoints_dir
        self.latest_path = self.paths.latest_checkpoint

    def write(
        self,
        checkpoint: CheckpointRecord,
        *,
        validate_artifacts: bool = True,
    ) -> CheckpointRecord:
        self._validate_identity(checkpoint)
        self.validate_checkpoint(
            checkpoint,
            validate_artifacts=validate_artifacts,
        )
        current = self.load_latest(
            required=False,
            validate_artifacts=validate_artifacts,
        )
        if current is not None and checkpoint.sequence <= current.sequence:
            raise ValueError(
                f"Stale checkpoint sequence {checkpoint.sequence}; "
                f"latest is {current.sequence}."
            )
        tagged_path = self._tagged_path(checkpoint.sequence)
        if tagged_path.exists():
            raise FileExistsError(f"Checkpoint already exists: {tagged_path}")
        payload = checkpoint.to_dict()
        AtomicJsonFile(tagged_path).write(payload)
        AtomicJsonFile(self.latest_path).write(payload)
        return checkpoint

    def load_latest(
        self,
        *,
        required: bool = True,
        validate_artifacts: bool = True,
    ) -> CheckpointRecord | None:
        candidates: list[Path] = []
        if self.latest_path.exists():
            candidates.append(self.latest_path)
        candidates.extend(
            sorted(self.checkpoints_dir.glob("checkpoint_????????.json"), reverse=True)
        )
        seen: set[Path] = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            try:
                checkpoint = CheckpointRecord.from_dict(AtomicJsonFile(path).read())
                self._validate_identity(checkpoint)
                self.validate_checkpoint(
                    checkpoint,
                    validate_artifacts=validate_artifacts,
                )
                return checkpoint
            except (OSError, TypeError, ValueError, RuntimeError):
                continue
        if required:
            raise FileNotFoundError(f"No valid checkpoint exists in {self.checkpoints_dir}")
        return None

    def history(self) -> list[CheckpointRecord]:
        records = []
        for path in sorted(self.checkpoints_dir.glob("checkpoint_????????.json")):
            try:
                checkpoint = CheckpointRecord.from_dict(AtomicJsonFile(path).read())
                self._validate_identity(checkpoint)
                self.validate_checkpoint(checkpoint)
                records.append(checkpoint)
            except (OSError, TypeError, ValueError, RuntimeError):
                continue
        return records

    def next_sequence(self, previous_sequence: int = -1) -> int:
        highest = int(previous_sequence)
        for path in self.checkpoints_dir.glob("checkpoint_????????.json"):
            try:
                highest = max(highest, int(path.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
        return highest + 1

    def validate_checkpoint(
        self,
        checkpoint: CheckpointRecord,
        *,
        validate_artifacts: bool = True,
    ) -> dict[str, Any]:
        state_path = self.run_dir / checkpoint.state_file.path
        state = load_json(
            state_path,
            expected_sha256=checkpoint.state_file.sha256,
            expected_type=dict,
        )
        validate_run_state(
            state,
            project_id=self.project_id,
            run_id=self.run_id,
            sequence=checkpoint.sequence,
            run_dir=self.run_dir,
            validate_artifacts=validate_artifacts,
        )
        if state.get("phase") != checkpoint.phase:
            raise ValueError("Checkpoint phase does not match its state file.")
        return state

    def load_state(
        self,
        checkpoint: CheckpointRecord,
        *,
        validate_artifacts: bool = True,
    ) -> dict[str, Any]:
        return self.validate_checkpoint(
            checkpoint,
            validate_artifacts=validate_artifacts,
        )

    def _validate_identity(self, checkpoint: CheckpointRecord) -> None:
        if checkpoint.project_id != self.project_id or checkpoint.run_id != self.run_id:
            raise ValueError("Checkpoint identity does not match its project run.")

    def _tagged_path(self, sequence: int) -> Path:
        return self.paths.checkpoint(sequence)


def validate_artifact_reference(
    reference: ArtifactReference,
    *,
    run_dir: str | Path,
) -> Path:
    logical_path = Path(run_dir) / reference.path
    if reference.path.endswith((".json", ".json.gz")):
        physical_path = resolve_json_path(logical_path)
        actual_checksum = (
            sha256_uncompressed_path(physical_path)
            if reference.path.endswith(".json")
            and physical_path.name.endswith(".gz")
            else sha256_path(physical_path)
        )
        if actual_checksum != reference.sha256:
            raise ValueError(f"Artifact checksum mismatch: {reference.path}")
        return physical_path
    if not logical_path.is_file():
        raise FileNotFoundError(f"Referenced artifact is missing: {logical_path}")
    if sha256_path(logical_path) != reference.sha256:
        raise ValueError(f"Artifact checksum mismatch: {reference.path}")
    return logical_path


def validate_run_state(
    payload: Mapping[str, Any],
    *,
    project_id: str,
    run_id: str,
    sequence: int,
    run_dir: str | Path,
    validate_artifacts: bool = True,
) -> None:
    if payload.get("schema_version") != STATE_SCHEMA_VERSION:
        raise RuntimeError("Unsupported memory-pathway run-state schema version.")
    if payload.get("project_id") != project_id or payload.get("run_id") != run_id:
        raise ValueError("Run-state identity mismatch.")
    if int(payload.get("sequence", -1)) != int(sequence):
        raise ValueError("Run-state sequence mismatch.")
    _validated_phase(payload.get("phase"))
    cursor = payload.get("cursor")
    if not isinstance(cursor, dict):
        raise TypeError("Run-state cursor must be an object.")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise TypeError("Run-state artifacts must be an object.")
    for key, raw_reference in artifacts.items():
        _validated_artifact_key(key)
        reference = ArtifactReference.from_dict(dict(raw_reference or {}))
        if validate_artifacts:
            validate_artifact_reference(reference, run_dir=run_dir)
    _json_text(payload.get("controller", {}))
    _json_text(payload.get("progress", {}))


class MemoryPathwayProjectStore:
    """Filesystem-backed memory-pathway projects and resumable runs."""

    def __init__(self, root_dir: str | Path | None = None):
        configured = str(os.environ.get(PROJECT_ROOT_ENV, "") or "").strip()
        default_root = Path(__file__).resolve().parents[1] / "memory_pathway_projects"
        self.root_dir = Path(
            root_dir
            or (Path(configured).expanduser() if configured else default_root)
        ).resolve()
        self.trash_dir = self.root_dir / ".trash"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.trash_dir.mkdir(parents=True, exist_ok=True)

    def list_projects(self, *, trashed: bool = False) -> list[ProjectRecord]:
        parent = self.trash_dir if trashed else self.root_dir
        records = []
        for directory in parent.iterdir():
            if not directory.is_dir() or (not trashed and directory.name.startswith(".")):
                continue
            try:
                record = ProjectRecord.from_dict(
                    AtomicJsonFile(directory / "project.json").read()
                )
                if record.trashed == bool(trashed):
                    records.append(record)
            except (OSError, TypeError, ValueError, RuntimeError):
                continue
        return sorted(
            records,
            key=lambda item: (item.updated_at, item.created_at, item.project_id),
            reverse=True,
        )

    def create_project(self, name: str) -> ProjectRecord:
        project_id = str(uuid4())
        now = utc_now_iso()
        project = ProjectRecord(
            project_id=project_id,
            name=_validated_name(name),
            created_at=now,
            updated_at=now,
        )
        directory = self.project_dir(project_id)
        directory.mkdir(parents=True, exist_ok=False)
        try:
            self.write_project(project)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return project

    def load_project(self, project_id: str, *, trashed: bool = False) -> ProjectRecord:
        directory = self.project_dir(project_id, trashed=trashed)
        project = ProjectRecord.from_dict(AtomicJsonFile(directory / "project.json").read())
        if project.trashed != bool(trashed):
            raise ValueError("Project trash state does not match its directory.")
        return project

    def write_project(self, project: ProjectRecord, *, trashed: bool | None = None) -> None:
        target_trashed = project.trashed if trashed is None else bool(trashed)
        AtomicJsonFile(
            self.project_dir(project.project_id, trashed=target_trashed) / "project.json"
        ).write(project.to_dict())

    def rename_project(self, project_id: str, name: str) -> ProjectRecord:
        project = self.load_project(project_id)
        project.name = _validated_name(name)
        project.updated_at = utc_now_iso()
        self.write_project(project)
        return project

    def trash_project(self, project_id: str) -> ProjectRecord:
        project = self.load_project(project_id)
        source = self.project_dir(project_id)
        destination = self.project_dir(project_id, trashed=True)
        if destination.exists():
            raise FileExistsError(f"Trash destination already exists: {destination}")
        os.replace(source, destination)
        project.trashed = True
        project.updated_at = utc_now_iso()
        try:
            self.write_project(project, trashed=True)
        except Exception:
            os.replace(destination, source)
            raise
        return project

    def restore_project(self, project_id: str) -> ProjectRecord:
        project = self.load_project(project_id, trashed=True)
        source = self.project_dir(project_id, trashed=True)
        destination = self.project_dir(project_id)
        if destination.exists():
            raise FileExistsError(f"Active project destination already exists: {destination}")
        os.replace(source, destination)
        project.trashed = False
        project.updated_at = utc_now_iso()
        try:
            self.write_project(project)
        except Exception:
            os.replace(destination, source)
            raise
        return project

    def purge_project(self, project_id: str) -> None:
        project = self.load_project(project_id, trashed=True)
        if not project.trashed:
            raise ValueError("Only trashed projects can be permanently deleted.")
        shutil.rmtree(self.project_dir(project_id, trashed=True))

    def project_dir(self, project_id: str, *, trashed: bool = False) -> Path:
        project_id = _validated_identifier(project_id, "project ID")
        return (self.trash_dir if trashed else self.root_dir) / project_id

    def run_dir(self, project_id: str, run_id: str) -> Path:
        return self.project_dir(project_id) / "runs" / _validated_identifier(run_id, "run ID")

    def run_paths(self, project_id: str, run_id: str) -> RunPaths:
        """Return the centralized filesystem paths for one project run."""
        return RunPaths(self.run_dir(project_id, run_id))

    def checkpoint_store(self, project_id: str, run_id: str) -> CheckpointStore:
        return CheckpointStore(self.run_dir(project_id, run_id), project_id, run_id)

    def list_run_ids(self, project_id: str) -> list[str]:
        """Return safe run-directory identifiers belonging to one project."""
        self.load_project(project_id)
        runs_dir = self.project_dir(project_id) / "runs"
        if not runs_dir.is_dir():
            return []
        run_ids = []
        for directory in runs_dir.iterdir():
            if not directory.is_dir():
                continue
            try:
                run_ids.append(_validated_identifier(directory.name, "run ID"))
            except ValueError:
                continue
        return sorted(run_ids)

    def load_run_state(
        self,
        project_id: str,
        run_id: str,
        *,
        validate_artifacts: bool = True,
    ) -> tuple[CheckpointRecord, dict[str, Any]]:
        """Load the newest valid checkpoint and state for any project run."""
        self.load_project(project_id)
        checkpoint_store = self.checkpoint_store(project_id, run_id)
        checkpoint = checkpoint_store.load_latest(
            validate_artifacts=validate_artifacts,
        )
        state = checkpoint_store.load_state(
            checkpoint,
            validate_artifacts=validate_artifacts,
        )
        return checkpoint, state

    def load_latest_checkpoint(self, project_id: str) -> CheckpointRecord:
        project = self.load_project(project_id)
        if not project.current_run_id:
            raise FileNotFoundError("Project has no current run.")
        return self.checkpoint_store(project_id, project.current_run_id).load_latest()

    def load_latest_state(self, project_id: str) -> tuple[CheckpointRecord, dict[str, Any]]:
        checkpoint = self.load_latest_checkpoint(project_id)
        state = self.checkpoint_store(project_id, checkpoint.run_id).load_state(checkpoint)
        return checkpoint, state

    def write_run_metadata(self, project_id: str, run_id: str, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        body["schema_version"] = RUN_SCHEMA_VERSION
        body["project_id"] = _validated_identifier(project_id, "project ID")
        body["run_id"] = _validated_identifier(run_id, "run ID")
        AtomicJsonFile(self.run_paths(project_id, run_id).run_metadata).write(body)

    def read_run_metadata(self, project_id: str, run_id: str) -> dict[str, Any]:
        payload = AtomicJsonFile(
            self.run_paths(project_id, run_id).run_metadata
        ).read()
        if payload.get("schema_version") != RUN_SCHEMA_VERSION:
            raise RuntimeError("Unsupported memory-pathway run schema version.")
        if payload.get("project_id") != project_id or payload.get("run_id") != run_id:
            raise ValueError("Run metadata identity mismatch.")
        return dict(payload)

    def update_project_from_checkpoint(self, checkpoint: CheckpointRecord) -> ProjectRecord:
        project = self.load_project(checkpoint.project_id)
        if project.current_run_id != checkpoint.run_id:
            raise ValueError("Checkpoint does not belong to the project's current run.")
        project.status = ProjectStatus(checkpoint.status)
        project.has_checkpoint = True
        project.checkpoint_sequence = checkpoint.sequence
        project.checkpoint_phase = checkpoint.phase
        project.updated_at = checkpoint.saved_at
        self.write_project(project)
        run = self.read_run_metadata(checkpoint.project_id, checkpoint.run_id)
        run["status"] = checkpoint.status
        run["phase"] = checkpoint.phase
        run["updated_at"] = checkpoint.saved_at
        self.write_run_metadata(checkpoint.project_id, checkpoint.run_id, run)
        return project

    def activate_run(self, project_id: str, run_id: str, checkpoint: CheckpointRecord) -> None:
        project = self.load_project(project_id)
        project.current_run_id = run_id
        project.status = ProjectStatus(checkpoint.status)
        project.has_checkpoint = True
        project.checkpoint_sequence = checkpoint.sequence
        project.checkpoint_phase = checkpoint.phase
        project.updated_at = checkpoint.saved_at
        self.write_project(project)


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "AtomicJsonFile",
    "AtomicTextFile",
    "ArtifactReference",
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointRecord",
    "CheckpointStore",
    "MemoryPathwayProjectStore",
    "PROJECT_ROOT_ENV",
    "ProjectManagerState",
    "ProjectRecord",
    "ProjectStatus",
    "RunPaths",
    "RUN_SCHEMA_VERSION",
    "STATE_SCHEMA_VERSION",
    "sha256_path",
    "utc_now_iso",
    "validate_artifact_reference",
    "validate_run_state",
]
