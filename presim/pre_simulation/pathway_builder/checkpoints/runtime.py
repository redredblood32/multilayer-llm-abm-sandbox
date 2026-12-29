"""Memory-pathway run artifacts, checkpoints, and resume hydration."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from shared_json_io import atomic_write_json_gzip, load_json, resolve_json_path

from pre_simulation.pathway_builder.checkpoints.models import (
    ARTIFACT_SCHEMA_VERSION,
    STATE_SCHEMA_VERSION,
    AtomicJsonFile,
    ArtifactReference,
    CheckpointRecord,
    MemoryPathwayProjectStore,
    ProjectStatus,
    sha256_path,
    utc_now_iso,
    validate_artifact_reference,
)
from pre_simulation.pathway_builder.checkpoints.paths import (
    RunPaths,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    canonical_profile_variables,
    flattened_profile_variable_names,
    project_profile_values,
)


SECRET_KEY_PATTERN = re.compile(
    r"(?:api[_-]?key|authorization|access[_-]?token|secret|password|bearer)",
    re.IGNORECASE,
)

CHAT_PROFILE_MANIFEST_SCHEMA_VERSION = "memory_pathway_chat_manifest.v1"
CHAT_PROFILE_SCHEMA_VERSION = "memory_pathway_chat_profile.v1"
CHAT_PROFILE_MANIFEST_ARTIFACT_KEY = "output.chat_manifest_json"
CHAT_PROFILE_MANIFEST_ARTIFACT_TYPE = "chat_profile_manifest"
CHAT_PROFILE_ARTIFACT_TYPE = "chat_profile"


@dataclass(frozen=True, slots=True)
class ArtifactWrite:
    key: str
    relative_path: str
    artifact_type: str
    data: Any


@dataclass(frozen=True, slots=True)
class RestoredRun:
    checkpoint: CheckpointRecord
    state: dict[str, Any]
    frozen_input: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CompletedRunSummary:
    project_id: str
    run_id: str
    completed_at: str
    profile_count: int
    pathway_count: int
    bundle_path: Path


@dataclass(frozen=True, slots=True)
class CompletedRunData:
    summary: CompletedRunSummary
    restored: RestoredRun
    bundle: dict[str, Any] | None
    chat_manifest: dict[str, Any] | None = None

    @property
    def manifest_backed(self) -> bool:
        return self.chat_manifest is not None


@dataclass(frozen=True, slots=True)
class CompletedChatProfileSummary:
    agent_id: str
    agent_type: str | None

    @property
    def label(self) -> str:
        type_label = self.agent_type or "Agent type unavailable"
        return f"{type_label} · Agent {self.agent_id}"


def sanitize_non_secret(value: Any) -> Any:
    """Return JSON-compatible run configuration with secret fields removed."""
    if isinstance(value, Mapping):
        return {
            str(key): sanitize_non_secret(item)
            for key, item in value.items()
            if not SECRET_KEY_PATTERN.search(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_non_secret(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_non_secret(value.item())
        except (TypeError, ValueError):
            pass
    raise ValueError(f"Unsupported run-state value: {type(value).__name__}")


def canonical_json_hash(value: Any) -> str:
    text = json.dumps(
        sanitize_non_secret(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _matches_json_relative_path(candidate: str, logical_json_path: str) -> bool:
    return candidate in {logical_json_path, logical_json_path + ".gz"}


class MemoryPathwayRunRepository:
    """Commit provider results and controller cursors to durable project runs."""

    def __init__(self, store: MemoryPathwayProjectStore):
        self.store = store
        self._completed_run_cache: dict[
            tuple[str, str],
            tuple[tuple[Any, ...], CompletedRunData],
        ] = {}
        self._completed_chat_profile_cache: dict[
            tuple[str, str],
            tuple[tuple[Any, ...], tuple[CompletedChatProfileSummary, ...]],
        ] = {}

    def start_run(
        self,
        project_id: str,
        *,
        frozen_input: Mapping[str, Any],
        controller: Mapping[str, Any],
        cursor: Mapping[str, Any],
        progress: Mapping[str, Any] | None = None,
    ) -> RestoredRun:
        project = self.store.load_project(project_id)
        run_id = str(uuid4())
        paths = self.store.run_paths(project_id, run_id)
        run_dir = paths.run_dir
        run_dir.mkdir(parents=True, exist_ok=False)
        created_at = utc_now_iso()
        clean_input = sanitize_non_secret(dict(frozen_input))
        clean_input["input_hash"] = canonical_json_hash(clean_input)
        try:
            self.store.write_run_metadata(
                project_id,
                run_id,
                {
                    "created_at": created_at,
                    "updated_at": created_at,
                    "status": ProjectStatus.RUNNING.value,
                    "phase": "queued",
                    "input_hash": clean_input["input_hash"],
                },
            )
            input_reference = self._write_json_artifact(
                project_id,
                run_id,
                ArtifactWrite(
                    key="input",
                    relative_path=RunPaths.RUN_INPUT_RELATIVE,
                    artifact_type="run_input",
                    data=clean_input,
                ),
            )
            state = self._state_payload(
                project_id=project_id,
                run_id=run_id,
                sequence=0,
                phase="queued",
                cursor=cursor,
                artifacts={"input": input_reference.to_dict()},
                controller=controller,
                progress=progress or {},
            )
            checkpoint = self._write_checkpoint(
                project_id,
                run_id,
                state,
                status=ProjectStatus.RUNNING.value,
            )
            self.store.activate_run(project.project_id, run_id, checkpoint)
            self.append_event(
                project_id,
                run_id,
                phase="queued",
                message="Run checkpoint zero committed",
                sequence=0,
            )
            return RestoredRun(checkpoint, state, clean_input)
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise

    def commit(
        self,
        project_id: str,
        *,
        phase: str,
        cursor: Mapping[str, Any],
        controller: Mapping[str, Any],
        progress: Mapping[str, Any] | None = None,
        artifact_writes: Iterable[ArtifactWrite] = (),
        artifact_references: Mapping[str, ArtifactReference] | None = None,
        status: str = ProjectStatus.RUNNING.value,
        last_error: str | None = None,
        event_message: str | None = None,
        validate_existing_artifacts: bool = True,
    ) -> RestoredRun:
        if validate_existing_artifacts:
            previous, previous_state = self.store.load_latest_state(project_id)
        else:
            project = self.store.load_project(project_id)
            if not project.current_run_id:
                raise FileNotFoundError("Project has no current run.")
            previous, previous_state = self.store.load_run_state(
                project_id,
                project.current_run_id,
                validate_artifacts=False,
            )
        run_id = previous.run_id
        checkpoint_store = self.store.checkpoint_store(project_id, run_id)
        sequence = checkpoint_store.next_sequence(previous.sequence)
        artifacts = dict(previous_state.get("artifacts") or {})
        referenced_paths = {
            str(reference.get("path")): (key, str(reference.get("sha256")))
            for key, reference in artifacts.items()
            if isinstance(reference, dict)
        }
        for write in artifact_writes:
            reference = self._write_json_artifact(
                project_id,
                run_id,
                write,
                referenced_paths=referenced_paths,
            )
            artifacts[str(write.key)] = reference.to_dict()
            referenced_paths[reference.path] = (str(write.key), reference.sha256)
        for raw_key, raw_reference in dict(artifact_references or {}).items():
            key = str(raw_key)
            reference = (
                raw_reference
                if isinstance(raw_reference, ArtifactReference)
                else ArtifactReference.from_dict(dict(raw_reference or {}))
            )
            validate_artifact_reference(
                reference,
                run_dir=self.store.run_dir(project_id, run_id),
            )
            existing = referenced_paths.get(reference.path)
            if existing and existing != (key, reference.sha256):
                raise ValueError(
                    f"Artifact path already belongs to {existing[0]}: {reference.path}"
                )
            artifacts[key] = reference.to_dict()
            referenced_paths[reference.path] = (key, reference.sha256)

        state = self._state_payload(
            project_id=project_id,
            run_id=run_id,
            sequence=sequence,
            phase=phase,
            cursor=cursor,
            artifacts=artifacts,
            controller=controller,
            progress=progress or {},
        )
        checkpoint = self._write_checkpoint(
            project_id,
            run_id,
            state,
            status=status,
            last_error=last_error,
            validate_artifacts=validate_existing_artifacts,
        )
        self.store.update_project_from_checkpoint(checkpoint)
        if event_message:
            self.append_event(
                project_id,
                run_id,
                phase=phase,
                message=event_message,
                sequence=sequence,
                status=status,
                error=last_error,
            )
        return RestoredRun(checkpoint, state, self.load_frozen_input(state, run_id))

    def resume(self, project_id: str) -> RestoredRun:
        checkpoint, state = self.store.load_latest_state(project_id)
        if checkpoint.status not in {
            ProjectStatus.INTERRUPTED.value,
            ProjectStatus.FAILED.value,
        }:
            raise RuntimeError("Only interrupted or failed runs can be continued.")
        return self.commit(
            project_id,
            phase=checkpoint.phase,
            cursor=state.get("cursor") or {},
            controller=state.get("controller") or {},
            progress=state.get("progress") or {},
            status=ProjectStatus.RUNNING.value,
            event_message="Run continued from durable checkpoint",
        )

    def interrupt(self, project_id: str, message: str) -> RestoredRun:
        checkpoint, state = self.store.load_latest_state(project_id)
        if checkpoint.status != ProjectStatus.RUNNING.value:
            return RestoredRun(checkpoint, state, self.load_frozen_input(state, checkpoint.run_id))
        return self.commit(
            project_id,
            phase=checkpoint.phase,
            cursor=state.get("cursor") or {},
            controller=state.get("controller") or {},
            progress=state.get("progress") or {},
            status=ProjectStatus.INTERRUPTED.value,
            last_error=str(message or "Run interrupted"),
            event_message="Run interrupted",
        )

    def fail(
        self,
        project_id: str,
        error: str,
        *,
        artifact_writes: Iterable[ArtifactWrite] = (),
    ) -> RestoredRun:
        checkpoint, state = self.store.load_latest_state(project_id)
        if checkpoint.status == ProjectStatus.COMPLETED.value:
            return RestoredRun(checkpoint, state, self.load_frozen_input(state, checkpoint.run_id))
        return self.commit(
            project_id,
            phase=checkpoint.phase,
            cursor=state.get("cursor") or {},
            controller=state.get("controller") or {},
            progress=state.get("progress") or {},
            artifact_writes=artifact_writes,
            status=ProjectStatus.FAILED.value,
            last_error=str(error or "Unknown memory-pathway run error"),
            event_message="Run failed",
        )

    def restore(
        self,
        project_id: str,
        *,
        validate_artifacts: bool = True,
    ) -> RestoredRun:
        if validate_artifacts:
            checkpoint, state = self.store.load_latest_state(project_id)
        else:
            project = self.store.load_project(project_id)
            if not project.current_run_id:
                raise FileNotFoundError("Project has no current run.")
            checkpoint, state = self.store.load_run_state(
                project_id,
                project.current_run_id,
                validate_artifacts=False,
            )
        return RestoredRun(
            checkpoint,
            state,
            self.load_frozen_input(state, checkpoint.run_id),
        )

    def list_completed_runs(self, project_id: str) -> list[CompletedRunSummary]:
        """Return newest-first validated completed runs for one project."""
        summaries = []
        for run_id in self.store.list_run_ids(project_id):
            try:
                summaries.append(self.load_completed_run(project_id, run_id).summary)
            except (OSError, TypeError, ValueError, RuntimeError, KeyError):
                continue
        return sorted(
            summaries,
            key=lambda summary: (
                _completion_sort_value(summary.completed_at),
                summary.run_id,
            ),
            reverse=True,
        )

    def list_completed_chat_runs(
        self,
        project_id: str,
    ) -> list[CompletedRunSummary]:
        """Return user-facing completed chat runs for one project.

        Per-agent-type Pathway Order child runs are durable implementation
        details. Their rows are merged into a separate aggregate run, so
        exposing both creates duplicate chat sessions.
        """
        summaries = []
        for run_id in self.store.list_run_ids(project_id):
            try:
                completed = self.load_completed_run(project_id, run_id)
                if _is_internal_pathway_order_child(completed.restored.state):
                    continue
                summaries.append(completed.summary)
            except (OSError, TypeError, ValueError, RuntimeError, KeyError):
                continue
        return sorted(
            summaries,
            key=lambda summary: (
                _completion_sort_value(summary.completed_at),
                summary.run_id,
            ),
            reverse=True,
        )

    def load_completed_run(
        self,
        project_id: str,
        run_id: str,
    ) -> CompletedRunData:
        """Load one completed run, preferring its lightweight chat manifest."""
        cache_key = (project_id, run_id)
        fingerprint = self._completed_run_fingerprint(project_id, run_id)
        cached = self._completed_run_cache.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]

        metadata = self.store.read_run_metadata(project_id, run_id)
        if metadata.get("status") != ProjectStatus.COMPLETED.value:
            raise ValueError("Run metadata is not completed.")
        if metadata.get("phase") != "complete":
            raise ValueError("Run metadata has not reached the complete phase.")

        checkpoint, state = self.store.load_run_state(
            project_id,
            run_id,
            validate_artifacts=False,
        )
        if checkpoint.status != ProjectStatus.COMPLETED.value:
            raise ValueError("The newest valid run checkpoint is not completed.")
        if checkpoint.phase != "complete" or state.get("phase") != "complete":
            raise ValueError("The completed run checkpoint has an invalid phase.")

        artifacts = dict(state.get("artifacts") or {})
        paths = self.store.run_paths(project_id, run_id)
        manifest_reference_data = dict(
            artifacts.get(CHAT_PROFILE_MANIFEST_ARTIFACT_KEY) or {}
        )
        raw_bundle = None
        chat_manifest = None
        if manifest_reference_data:
            manifest_reference = ArtifactReference.from_dict(
                manifest_reference_data
            )
            chat_manifest = self.load_artifact_data(
                project_id,
                run_id,
                manifest_reference,
                expected_type=CHAT_PROFILE_MANIFEST_ARTIFACT_TYPE,
            )
            profile_count, pathway_count = _validate_chat_profile_manifest(
                chat_manifest,
                artifacts,
            )
            raw_bundle_reference = dict(artifacts.get("output.bundle_json") or {})
            bundle_path = (
                resolve_json_path(
                    paths.run_dir
                    / ArtifactReference.from_dict(raw_bundle_reference).path
                )
                if raw_bundle_reference
                else resolve_json_path(paths.bundle_json)
            )
        else:
            checkpoint, state = self.store.load_run_state(project_id, run_id)
            artifacts = dict(state.get("artifacts") or {})
            raw_reference = dict(artifacts.get("output.bundle_json") or {})
            if not raw_reference:
                raise KeyError("output.bundle_json")
            bundle_reference = ArtifactReference.from_dict(raw_reference)
            if not _matches_json_relative_path(
                bundle_reference.path,
                RunPaths.BUNDLE_JSON_RELATIVE,
            ):
                raise ValueError(
                    "Completed run bundle is not at the centralized bundle path."
                )
            logical_bundle_path = paths.run_dir / bundle_reference.path
            raw_bundle = load_json(
                logical_bundle_path,
                expected_sha256=bundle_reference.sha256,
                expected_type=dict,
            )
            bundle_path = resolve_json_path(logical_bundle_path)
            profile_count, pathway_count = _validate_completed_chat_bundle(
                raw_bundle
            )

        restored = RestoredRun(
            checkpoint=checkpoint,
            state=state,
            frozen_input=self.load_frozen_input(state, run_id),
        )
        summary = CompletedRunSummary(
            project_id=project_id,
            run_id=run_id,
            completed_at=checkpoint.saved_at,
            profile_count=profile_count,
            pathway_count=pathway_count,
            bundle_path=bundle_path.resolve(),
        )
        completed_run = CompletedRunData(
            summary=summary,
            restored=restored,
            bundle=raw_bundle,
            chat_manifest=chat_manifest,
        )
        final_fingerprint = self._completed_run_fingerprint(project_id, run_id)
        if final_fingerprint != fingerprint:
            raise OSError("Completed run files changed while history was loading.")
        # Legacy runs may have one monolithic bundle. Do not retain that large
        # object in the repository cache; manifest-backed runs remain cheap.
        if raw_bundle is None:
            self._completed_run_cache[cache_key] = (final_fingerprint, completed_run)
        return completed_run

    def list_completed_chat_profiles(
        self,
        project_id: str,
        run_id: str,
    ) -> list[CompletedChatProfileSummary]:
        """Return ordered agent identifiers and types for one completed chat run."""
        cache_key = (project_id, run_id)
        fingerprint = self._completed_run_fingerprint(project_id, run_id)
        cached = self._completed_chat_profile_cache.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            return list(cached[1])

        completed = self.load_completed_run(project_id, run_id)
        if completed.chat_manifest is None:
            rows = list((completed.bundle or {}).get("chat_rows", []) or [])
            summaries = _chat_profile_summaries_from_rows(rows)
        else:
            entries = list(completed.chat_manifest.get("profiles", []) or [])
            fallback_types: dict[str, str | None] = {}
            if any(
                _optional_agent_type(entry.get("agent_type")) is None
                for entry in entries
            ):
                bundle = self._load_verified_completed_bundle(completed)
                fallback_types = {
                    summary.agent_id: summary.agent_type
                    for summary in _chat_profile_summaries_from_rows(
                        list(bundle.get("chat_rows", []) or [])
                    )
                }
            summaries = [
                CompletedChatProfileSummary(
                    agent_id=str(entry.get("agent_id")),
                    agent_type=(
                        _optional_agent_type(entry.get("agent_type"))
                        or fallback_types.get(str(entry.get("agent_id")))
                    ),
                )
                for entry in entries
            ]

        final_fingerprint = self._completed_run_fingerprint(project_id, run_id)
        if final_fingerprint != fingerprint:
            raise OSError(
                "Completed run files changed while chat profiles were loading."
            )
        frozen_summaries = tuple(summaries)
        self._completed_chat_profile_cache[cache_key] = (
            final_fingerprint,
            frozen_summaries,
        )
        return list(frozen_summaries)

    def load_completed_chat_profile(
        self,
        project_id: str,
        run_id: str,
        agent_id: Any,
    ) -> dict[str, Any]:
        """Load and validate only the selected completed-run chat profile."""
        completed = self.load_completed_run(project_id, run_id)
        agent_key = str(agent_id)
        if completed.chat_manifest is None:
            rows = list((completed.bundle or {}).get("chat_rows", []) or [])
            matches = [row for row in rows if str(row.get("id")) == agent_key]
            if len(matches) != 1:
                raise KeyError(f"Unknown completed-run agent ID: {agent_key}")
            row = matches[0]
            profile = _decode_bundle_cell(
                row.get("vars_and_values", {}),
                label=f"agent {agent_key} profile",
                expected_type=dict,
            )
            pathways = _decode_bundle_cell(
                row.get("pathways", []),
                label=f"agent {agent_key} pathways",
                expected_type=list,
            )
            variable_names = flattened_profile_variable_names(profile)
            profile = project_profile_values(profile, variable_names)
            profile["id"] = agent_key
            return {
                "schema_version": CHAT_PROFILE_SCHEMA_VERSION,
                "agent_id": agent_key,
                "profile": profile,
                "variable_names": variable_names,
                "pathways": pathways,
            }

        entry = next(
            (
                item
                for item in completed.chat_manifest.get("profiles", [])
                if str(item.get("agent_id")) == agent_key
            ),
            None,
        )
        if entry is None:
            raise KeyError(f"Unknown completed-run agent ID: {agent_key}")
        artifact_key = str(entry.get("artifact_key") or "")
        raw_reference = dict(
            (completed.restored.state.get("artifacts") or {}).get(artifact_key)
            or {}
        )
        if not raw_reference:
            raise KeyError(f"Missing chat profile artifact: {artifact_key}")
        payload = self.load_artifact_data(
            project_id,
            run_id,
            ArtifactReference.from_dict(raw_reference),
            expected_type=CHAT_PROFILE_ARTIFACT_TYPE,
        )
        return _validate_chat_profile_payload(
            payload,
            expected_agent_id=agent_key,
            expected_pathway_count=int(entry.get("pathway_count", 0) or 0),
        )

    def _load_verified_completed_bundle(
        self,
        completed: CompletedRunData,
    ) -> dict[str, Any]:
        """Load a completed run bundle once through its checksum reference."""
        if completed.bundle is not None:
            return completed.bundle

        project_id = completed.summary.project_id
        run_id = completed.summary.run_id
        raw_reference = dict(
            (completed.restored.state.get("artifacts") or {}).get(
                "output.bundle_json"
            )
            or {}
        )
        if not raw_reference:
            raise KeyError("output.bundle_json")
        reference = ArtifactReference.from_dict(raw_reference)
        if not _matches_json_relative_path(
            reference.path,
            RunPaths.BUNDLE_JSON_RELATIVE,
        ):
            raise ValueError(
                "Completed run bundle is not at the centralized bundle path."
            )
        bundle = load_json(
            self.store.run_dir(project_id, run_id) / reference.path,
            expected_sha256=reference.sha256,
            expected_type=dict,
        )
        _validate_completed_chat_bundle(bundle)
        return bundle

    def _completed_run_fingerprint(
        self,
        project_id: str,
        run_id: str,
    ) -> tuple[Any, ...]:
        """Return cheap invalidation data for immutable completed-run reads."""
        paths = self.store.run_paths(project_id, run_id)
        run_dir = paths.run_dir
        candidates = [
            paths.run_metadata,
            paths.latest_checkpoint,
            paths.run_input,
            Path(str(paths.run_input) + ".gz"),
            paths.bundle_json,
            Path(str(paths.bundle_json) + ".gz"),
        ]
        candidates.extend(sorted(paths.chat_profiles_dir.glob("*.json")))
        candidates.extend(sorted(paths.chat_profiles_dir.glob("*.json.gz")))
        candidates.extend(
            sorted(paths.checkpoints_dir.glob("checkpoint_*.json"))
        )
        candidates.extend(sorted(paths.state_dir.glob("checkpoint_*.json")))
        candidates.extend(sorted(paths.state_dir.glob("checkpoint_*.json.gz")))
        fingerprint = []
        for path in candidates:
            try:
                stat = path.stat()
            except OSError:
                fingerprint.append((str(path.relative_to(run_dir)), None, None))
            else:
                fingerprint.append(
                    (
                        str(path.relative_to(run_dir)),
                        int(stat.st_mtime_ns),
                        int(stat.st_size),
                    )
                )
        return tuple(fingerprint)

    def load_frozen_input(self, state: Mapping[str, Any], run_id: str) -> dict[str, Any]:
        input_reference = ArtifactReference.from_dict(
            dict((state.get("artifacts") or {}).get("input") or {})
        )
        return self.load_artifact_data(
            str(state.get("project_id")),
            run_id,
            input_reference,
            expected_type="run_input",
        )

    def load_artifact_data(
        self,
        project_id: str,
        run_id: str,
        reference: ArtifactReference,
        *,
        expected_type: str | None = None,
    ) -> Any:
        payload = load_json(
            self.store.run_dir(project_id, run_id) / reference.path,
            expected_sha256=reference.sha256,
            expected_type=dict,
        )
        if payload.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise RuntimeError("Unsupported memory-pathway artifact schema version.")
        if payload.get("project_id") != project_id or payload.get("run_id") != run_id:
            raise ValueError("Artifact identity mismatch.")
        if expected_type and payload.get("artifact_type") != expected_type:
            raise ValueError("Artifact type mismatch.")
        return payload.get("data")

    def artifact_data_by_key(self, restored: RestoredRun, key: str) -> Any:
        raw_reference = dict((restored.state.get("artifacts") or {}).get(key) or {})
        if not raw_reference:
            raise KeyError(key)
        reference = ArtifactReference.from_dict(raw_reference)
        return self.load_artifact_data(
            restored.checkpoint.project_id,
            restored.checkpoint.run_id,
            reference,
        )

    def register_plain_file(
        self,
        project_id: str,
        run_id: str,
        *,
        relative_path: str,
        artifact_type: str,
    ) -> ArtifactReference:
        reference = ArtifactReference.from_dict(
            {
                "path": relative_path,
                "sha256": sha256_path(self.store.run_dir(project_id, run_id) / relative_path),
                "artifact_type": artifact_type,
            }
        )
        return reference

    def append_event(
        self,
        project_id: str,
        run_id: str,
        *,
        phase: str,
        message: str,
        **metadata: Any,
    ) -> None:
        event = {
            "time": utc_now_iso(),
            "phase": str(phase),
            "message": str(message),
        }
        event.update(
            {
                str(key): sanitize_non_secret(value)
                for key, value in metadata.items()
                if value is not None
            }
        )
        path = self.store.run_paths(project_id, run_id).events
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            os.write(descriptor, line.encode("utf-8"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _write_json_artifact(
        self,
        project_id: str,
        run_id: str,
        write: ArtifactWrite,
        *,
        referenced_paths: Mapping[str, tuple[str, str]] | None = None,
    ) -> ArtifactReference:
        body = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "project_id": project_id,
            "run_id": run_id,
            "artifact_key": str(write.key),
            "artifact_type": str(write.artifact_type),
            "saved_at": utc_now_iso(),
            "data": sanitize_non_secret(write.data),
        }
        run_dir = self.store.run_dir(project_id, run_id)
        logical_relative = str(write.relative_path)
        compressed_relative = (
            logical_relative
            if logical_relative.endswith(".gz")
            else logical_relative + ".gz"
        )
        known_references = referenced_paths or {}
        existing_relative = (
            logical_relative
            if logical_relative in known_references
            else compressed_relative
            if compressed_relative in known_references
            else None
        )
        existing = known_references.get(existing_relative) if existing_relative else None
        if existing and existing_relative is not None:
            existing_path = run_dir / existing_relative
            existing_payload = load_json(
                existing_path,
                expected_sha256=existing[1],
                expected_type=dict,
            )
            if existing_payload.get("data") != body["data"]:
                raise ValueError(f"Cannot overwrite committed artifact: {write.relative_path}")
            return ArtifactReference.from_dict(
                {
                    "path": existing_relative,
                    "sha256": existing[1],
                    "artifact_type": write.artifact_type,
                }
            )
        stored = atomic_write_json_gzip(run_dir / logical_relative, body)
        checked = load_json(
            stored.path,
            expected_sha256=stored.sha256,
            expected_type=dict,
        )
        if (
            checked.get("schema_version") != ARTIFACT_SCHEMA_VERSION
            or checked.get("project_id") != project_id
            or checked.get("run_id") != run_id
            or checked.get("artifact_key") != write.key
            or checked.get("artifact_type") != write.artifact_type
        ):
            raise ValueError(f"Artifact read-back validation failed: {write.relative_path}")
        return ArtifactReference.from_dict(
            {
                "path": self.store.run_paths(project_id, run_id).relative(stored.path),
                "sha256": stored.sha256,
                "artifact_type": write.artifact_type,
            }
        )

    def _state_payload(
        self,
        *,
        project_id: str,
        run_id: str,
        sequence: int,
        phase: str,
        cursor: Mapping[str, Any],
        artifacts: Mapping[str, Any],
        controller: Mapping[str, Any],
        progress: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "project_id": project_id,
            "run_id": run_id,
            "sequence": int(sequence),
            "phase": str(phase),
            "cursor": sanitize_non_secret(dict(cursor)),
            "artifacts": sanitize_non_secret(dict(artifacts)),
            "controller": sanitize_non_secret(dict(controller)),
            "progress": sanitize_non_secret(dict(progress)),
            "saved_at": utc_now_iso(),
        }

    def _write_checkpoint(
        self,
        project_id: str,
        run_id: str,
        state: Mapping[str, Any],
        *,
        status: str,
        last_error: str | None = None,
        validate_artifacts: bool = True,
    ) -> CheckpointRecord:
        sequence = int(state["sequence"])
        paths = self.store.run_paths(project_id, run_id)
        state_path = AtomicJsonFile(
            paths.state_checkpoint(sequence), compressed=True
        ).write(dict(state))
        state_relative_path = paths.relative(state_path)
        state_reference = ArtifactReference.from_dict(
            {
                "path": state_relative_path,
                "sha256": sha256_path(state_path),
                "artifact_type": "run_state",
            }
        )
        checkpoint = CheckpointRecord(
            project_id=project_id,
            run_id=run_id,
            sequence=sequence,
            status=str(status),
            phase=str(state["phase"]),
            state_file=state_reference,
            saved_at=str(state["saved_at"]),
            last_error=(str(last_error) if last_error is not None else None),
        )
        self.store.checkpoint_store(project_id, run_id).write(
            checkpoint,
            validate_artifacts=validate_artifacts,
        )
        return checkpoint


def _completion_sort_value(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _is_internal_pathway_order_child(state: Mapping[str, Any]) -> bool:
    controller = state.get("controller") or {}
    if not isinstance(controller, Mapping):
        return False
    return bool(str(controller.get("pathway_order_id") or "").strip())


def _optional_agent_type(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    clean = value.strip()
    return clean or None


def _chat_profile_summaries_from_rows(
    rows: Iterable[Mapping[str, Any]],
) -> list[CompletedChatProfileSummary]:
    summaries = []
    seen_agent_ids = set()
    for index, row in enumerate(rows or [], start=1):
        if not isinstance(row, Mapping):
            raise TypeError(f"Completed chat row {index} is not an object.")
        raw_agent_id = row.get("id")
        if raw_agent_id is None or isinstance(raw_agent_id, (dict, list)):
            raise ValueError(f"Completed chat row {index} has no usable agent ID.")
        agent_id = str(raw_agent_id).strip()
        if not agent_id:
            raise ValueError(f"Completed chat row {index} has an empty agent ID.")
        if agent_id in seen_agent_ids:
            raise ValueError(
                f"Completed chat rows contain duplicate agent ID {agent_id!r}."
            )
        seen_agent_ids.add(agent_id)
        summaries.append(
            CompletedChatProfileSummary(
                agent_id=agent_id,
                agent_type=_optional_agent_type(row.get("agent_type")),
            )
        )
    return summaries


def _decode_bundle_cell(value: Any, *, label: str, expected_type: type) -> Any:
    decoded = value
    if isinstance(decoded, str):
        try:
            decoded = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid {label} JSON: {exc}") from exc
    if not isinstance(decoded, expected_type):
        raise TypeError(f"Completed run {label} must be a {expected_type.__name__}.")
    return decoded


def build_chat_profile_artifact_writes(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[ArtifactWrite, ...]:
    """Build ordered per-profile chat artifacts and their lightweight manifest."""
    writes = []
    entries = []
    seen_agent_ids = set()
    pathway_count = 0
    for index, row in enumerate(rows or []):
        if not isinstance(row, Mapping):
            raise TypeError(f"Chat row {index + 1} is not an object.")
        raw_agent_id = row.get("id")
        if raw_agent_id is None or isinstance(raw_agent_id, (dict, list)):
            raise ValueError(f"Chat row {index + 1} has no usable agent ID.")
        agent_id = str(raw_agent_id).strip()
        if not agent_id:
            raise ValueError(f"Chat row {index + 1} has an empty agent ID.")
        if agent_id in seen_agent_ids:
            raise ValueError(
                f"Chat rows contain duplicate normalized agent ID {agent_id!r}."
            )
        seen_agent_ids.add(agent_id)
        profile = dict(_decode_bundle_cell(
            row.get("vars_and_values", {}),
            label=f"chat row {index + 1} profile",
            expected_type=dict,
        ))
        canonical_profile_variables(profile)
        pathways = list(_decode_bundle_cell(
            row.get("pathways", []),
            label=f"chat row {index + 1} pathways",
            expected_type=list,
        ))
        if any(not isinstance(pathway, Mapping) for pathway in pathways):
            raise TypeError(
                f"Chat row {index + 1} contains a non-object pathway."
            )
        profile["id"] = agent_id
        artifact_key = f"output.chat_profile.p{index:05d}"
        writes.append(ArtifactWrite(
            key=artifact_key,
            relative_path=RunPaths.chat_profile_relative(index),
            artifact_type=CHAT_PROFILE_ARTIFACT_TYPE,
            data={
                "schema_version": CHAT_PROFILE_SCHEMA_VERSION,
                "agent_id": agent_id,
                "profile": profile,
                "pathways": pathways,
            },
        ))
        entry = {
            "agent_id": agent_id,
            "artifact_key": artifact_key,
            "pathway_count": len(pathways),
        }
        agent_type = _optional_agent_type(row.get("agent_type"))
        if agent_type is not None:
            entry["agent_type"] = agent_type
        entries.append(entry)
        pathway_count += len(pathways)
    if not entries:
        raise ValueError("Cannot build a chat manifest without profile rows.")
    writes.append(ArtifactWrite(
        key=CHAT_PROFILE_MANIFEST_ARTIFACT_KEY,
        relative_path=RunPaths.CHAT_PROFILE_MANIFEST_RELATIVE,
        artifact_type=CHAT_PROFILE_MANIFEST_ARTIFACT_TYPE,
        data={
            "schema_version": CHAT_PROFILE_MANIFEST_SCHEMA_VERSION,
            "profile_count": len(entries),
            "pathway_count": pathway_count,
            "profiles": entries,
        },
    ))
    return tuple(writes)


def _validate_chat_profile_manifest(
    manifest: Any,
    artifacts: Mapping[str, Any],
) -> tuple[int, int]:
    if not isinstance(manifest, Mapping):
        raise TypeError("Completed run chat manifest must be an object.")
    if manifest.get("schema_version") != CHAT_PROFILE_MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("Unsupported completed chat manifest schema.")
    profiles = manifest.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("Completed run chat manifest contains no profiles.")
    seen_ids = set()
    seen_artifact_keys = set()
    pathway_count = 0
    for index, entry in enumerate(profiles, start=1):
        if not isinstance(entry, Mapping):
            raise TypeError(f"Chat manifest profile {index} is not an object.")
        agent_id = entry.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError(f"Chat manifest profile {index} has an invalid agent ID.")
        if agent_id in seen_ids:
            raise ValueError(f"Chat manifest contains duplicate agent ID {agent_id!r}.")
        seen_ids.add(agent_id)
        if "agent_type" in entry and _optional_agent_type(
            entry.get("agent_type")
        ) is None:
            raise ValueError(
                f"Chat manifest profile {index} has an invalid agent type."
            )
        artifact_key = str(entry.get("artifact_key") or "")
        if not artifact_key or artifact_key in seen_artifact_keys:
            raise ValueError(f"Chat manifest profile {index} has an invalid artifact key.")
        if artifact_key not in artifacts:
            raise KeyError(artifact_key)
        seen_artifact_keys.add(artifact_key)
        raw_count = entry.get("pathway_count")
        if not isinstance(raw_count, int) or raw_count < 0:
            raise ValueError(
                f"Chat manifest profile {index} has an invalid pathway count."
            )
        pathway_count += raw_count
    if manifest.get("profile_count") != len(profiles):
        raise ValueError("Chat manifest profile count does not match its entries.")
    if manifest.get("pathway_count") != pathway_count:
        raise ValueError("Chat manifest pathway count does not match its entries.")
    return len(profiles), pathway_count


def _validate_chat_profile_payload(
    payload: Any,
    *,
    expected_agent_id: str,
    expected_pathway_count: int,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("Completed chat profile must be an object.")
    if payload.get("schema_version") != CHAT_PROFILE_SCHEMA_VERSION:
        raise RuntimeError("Unsupported completed chat profile schema.")
    agent_id = payload.get("agent_id")
    if agent_id != expected_agent_id:
        raise ValueError("Completed chat profile agent identity mismatch.")
    profile = payload.get("profile")
    pathways = payload.get("pathways")
    if not isinstance(profile, Mapping):
        raise TypeError("Completed chat profile values must be an object.")
    if not isinstance(pathways, list) or any(
        not isinstance(pathway, Mapping) for pathway in pathways
    ):
        raise TypeError("Completed chat profile pathways must be a list of objects.")
    if len(pathways) != expected_pathway_count:
        raise ValueError("Completed chat profile pathway count mismatch.")
    variable_names = flattened_profile_variable_names(profile)
    clean_profile = project_profile_values(profile, variable_names)
    clean_profile["id"] = expected_agent_id
    return {
        "schema_version": CHAT_PROFILE_SCHEMA_VERSION,
        "agent_id": expected_agent_id,
        "profile": clean_profile,
        "variable_names": variable_names,
        "pathways": [dict(pathway) for pathway in pathways],
    }


def _validate_completed_chat_bundle(bundle: Mapping[str, Any]) -> tuple[int, int]:
    if bundle.get("schema_version") != "memory_pathway_bundle.v1":
        raise RuntimeError("Unsupported completed memory-pathway bundle schema.")
    rows = bundle.get("chat_rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Completed run bundle contains no chat rows.")

    seen_ids = set()
    pathway_count = 0
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise TypeError(f"Completed run chat row {row_number} is not an object.")
        agent_id = row.get("id")
        if agent_id is None or isinstance(agent_id, (dict, list)):
            raise ValueError(f"Completed run chat row {row_number} has no usable agent ID.")
        identity_key = json.dumps(
            sanitize_non_secret(agent_id),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        if identity_key in seen_ids:
            raise ValueError(f"Completed run contains duplicate agent ID {agent_id!r}.")
        seen_ids.add(identity_key)
        _decode_bundle_cell(
            row.get("vars_and_values", {}),
            label=f"chat row {row_number} profile",
            expected_type=dict,
        )
        pathways = _decode_bundle_cell(
            row.get("pathways", []),
            label=f"chat row {row_number} pathways",
            expected_type=list,
        )
        if any(not isinstance(pathway, Mapping) for pathway in pathways):
            raise TypeError(
                f"Completed run chat row {row_number} contains a non-object pathway."
            )
        pathway_count += len(pathways)
    return len(rows), pathway_count


__all__ = [
    "ArtifactWrite",
    "CHAT_PROFILE_ARTIFACT_TYPE",
    "CHAT_PROFILE_MANIFEST_ARTIFACT_KEY",
    "CHAT_PROFILE_MANIFEST_ARTIFACT_TYPE",
    "CHAT_PROFILE_MANIFEST_SCHEMA_VERSION",
    "CHAT_PROFILE_SCHEMA_VERSION",
    "CompletedChatProfileSummary",
    "CompletedRunData",
    "CompletedRunSummary",
    "MemoryPathwayRunRepository",
    "RestoredRun",
    "build_chat_profile_artifact_writes",
    "canonical_json_hash",
    "sanitize_non_secret",
]
