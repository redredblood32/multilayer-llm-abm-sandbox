from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import threading
import time
from typing import Any, Iterator, Mapping, MutableMapping
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from shared_json_io import platform_io

from .models import (
    ARTIFACT_CHECKPOINT_SCHEMA_VERSION,
    ARTIFACT_KIND,
    ARTIFACT_SCHEMA_VERSION,
    ARTIFACT_STATUSES,
    ArtifactCatalog,
    ArtifactIssue,
    ArtifactListingRecord,
    ArtifactMetadataCatalog,
    ArtifactMetadataRepairResult,
    ArtifactProjectRecord,
    ArtifactRecord,
    ArtifactSnapshot,
    LoadedArtifact,
)
from .validation import (
    ArtifactConflictError,
    ArtifactCleanupError,
    ArtifactCorruptError,
    ArtifactNotFoundError,
    ArtifactNameValidationError,
    ArtifactPathError,
    ArtifactProjectNotFoundError,
    ArtifactValidationError,
    display_metadata_from_validated_payload,
    payload_checksum,
    validate_artifact_payload,
    validate_authoring_envelope,
    validate_run_id,
    validate_snapshot_sections,
    validate_display_metadata,
)


_CATALOG_FILENAME = "artifact_projects.json"
_CATALOG_LOCK_FILENAME = ".artifact_projects.lock"
_CATALOG_KIND = "simulation_artifact_project_catalog"
_MAX_NAME_LENGTH = 100
_ARTIFACT_FILE_PREFIXES = {
    ARTIFACT_SCHEMA_VERSION: "simulation_design_artifact_v1_",
    ARTIFACT_CHECKPOINT_SCHEMA_VERSION: "simulation_design_artifact_v2_",
}
_PROJECT_REQUIRED_FIELDS = frozenset({"name", "created_at", "updated_at"})
_PROJECT_OPTIONAL_FIELDS = frozenset({"checkpoint_high_water"})
_REGISTRATION_REQUIRED_FIELDS = frozenset(
    {"project_id", "name", "registered_at", "path"}
)
_REGISTRATION_OPTIONAL_FIELDS = frozenset(
    {"checkpoint_sequence", "request_id", "display_metadata"}
)
CHECKPOINT_DISPLAY_TIMEZONE = "Australia/Brisbane"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
# Bound on sequence numbers consumed while skipping custom-title collisions.
_MAX_CHECKPOINT_NAME_ATTEMPTS = 1000
_METADATA_CACHE_VERSION = "artifact_metadata_listing.v1"


def format_checkpoint_name(
    sequence: int,
    origin_page: str,
    created_at: str,
    *,
    display_timezone: str = CHECKPOINT_DISPLAY_TIMEZONE,
) -> str:
    """``Checkpoint 007 · Execution · 28 Oct 2026, 15:10`` in display time.

    Stored timestamps stay UTC; only the display name uses ``display_timezone``.
    The origin is shortened when the name would exceed the title limit.
    """

    moment = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
    local = moment.astimezone(ZoneInfo(display_timezone))
    stamp = (
        f"{local.day} {_MONTHS[local.month - 1]} {local.year}, "
        f"{local.hour:02d}:{local.minute:02d}"
    )
    number = f"Checkpoint {int(sequence):03d}"
    origin = " ".join(str(origin_page or "").split()) or "Preview"
    name = f"{number} · {origin} · {stamp}"
    overflow = len(name) - _MAX_NAME_LENGTH
    if overflow > 0:
        keep = max(1, len(origin) - overflow - 1)
        name = f"{number} · {origin[:keep].rstrip()}… · {stamp}"
    return name


class ArtifactRepository:
    """Project-aware filesystem repository for strict artifact v1/v2 files.

    ``save()`` writes version 1. Only ``save_checkpoint()`` writes version 2.
    Every catalog mutation runs inside ``_catalog_transaction()``: the
    instance RLock plus an exclusive file lock on a lock file in the runtime
    root, so separate repository instances and processes never overwrite
    each other's sequence or registration updates. The catalog is re-read
    inside the lock.
    """

    def __init__(self, runtime_root: str | Path) -> None:
        self.runtime_root = Path(runtime_root).expanduser().resolve()
        self.catalog_path = self.runtime_root / _CATALOG_FILENAME
        self.lock_path = self.runtime_root / _CATALOG_LOCK_FILENAME
        self._lock = threading.RLock()
        self._lock_depth = 0

    @contextmanager
    def _catalog_transaction(self) -> Iterator[None]:
        with self._lock:
            if self._lock_depth:
                # Re-entrant use by the same thread already holds the flock.
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return
            self.runtime_root.mkdir(parents=True, exist_ok=True)
            if self.lock_path.is_symlink():
                raise ArtifactPathError(
                    "Symbolic-link artifact catalog locks are not supported."
                )
            descriptor = os.open(
                self.lock_path, os.O_RDWR | os.O_CREAT, 0o644
            )
            try:
                platform_io.lock(descriptor)
                self._lock_depth = 1
                try:
                    yield
                finally:
                    self._lock_depth = 0
                    platform_io.unlock(descriptor)
            finally:
                os.close(descriptor)

    def list_projects(self) -> tuple[ArtifactProjectRecord, ...]:
        with self._lock:
            catalog = self._read_catalog()
            counts: dict[str, int] = {}
            for registration in catalog["artifacts"].values():
                project_id = registration["project_id"]
                counts[project_id] = counts.get(project_id, 0) + 1
            records = [
                ArtifactProjectRecord(
                    project_id=project_id,
                    name=project["name"],
                    created_at=project["created_at"],
                    updated_at=project["updated_at"],
                    artifact_count=counts.get(project_id, 0),
                    checkpoint_high_water=int(
                        project.get("checkpoint_high_water", 0)
                    ),
                )
                for project_id, project in catalog["projects"].items()
            ]
            records.sort(
                key=lambda item: (item.updated_at, item.project_id), reverse=True
            )
            return tuple(records)

    def create_project(self, name: str) -> ArtifactProjectRecord:
        normalized_name = self._name(name, label="Project name")
        with self._catalog_transaction():
            catalog = self._read_catalog()
            self._assert_unique_project_name(catalog, normalized_name)
            now = self._utc_now()
            project_id = str(uuid4())
            catalog["projects"][project_id] = {
                "name": normalized_name,
                "created_at": now,
                "updated_at": now,
            }
            self._write_catalog(catalog)
            return ArtifactProjectRecord(
                project_id=project_id,
                name=normalized_name,
                created_at=now,
                updated_at=now,
                artifact_count=0,
            )

    def rename_project(self, project_id: str, name: str) -> ArtifactProjectRecord:
        normalized_id = self._project_id(project_id)
        normalized_name = self._name(name, label="Project name")
        with self._catalog_transaction():
            catalog = self._read_catalog()
            project = self._require_project(catalog, normalized_id)
            self._assert_unique_project_name(
                catalog, normalized_name, excluding=normalized_id
            )
            now = self._utc_now()
            project["name"] = normalized_name
            project["updated_at"] = now
            self._write_catalog(catalog)
            count = sum(
                registration["project_id"] == normalized_id
                for registration in catalog["artifacts"].values()
            )
            return ArtifactProjectRecord(
                project_id=normalized_id,
                name=normalized_name,
                created_at=project["created_at"],
                updated_at=now,
                artifact_count=count,
                checkpoint_high_water=int(project.get("checkpoint_high_water", 0)),
            )

    def delete_project(self, project_id: str) -> None:
        normalized_id = self._project_id(project_id)
        with self._catalog_transaction():
            catalog = self._read_catalog()
            self._require_project(catalog, normalized_id)
            artifact_ids = [
                artifact_id
                for artifact_id, registration in catalog["artifacts"].items()
                if registration["project_id"] == normalized_id
            ]
            self._delete_registrations(
                catalog,
                artifact_ids=artifact_ids,
                project_id=normalized_id,
            )

    def discover(self, project_id: str) -> ArtifactCatalog:
        normalized_id = self._project_id(project_id)
        with self._lock:
            catalog = self._read_catalog()
            self._require_project(catalog, normalized_id)
            records: list[ArtifactRecord] = []
            issues: list[ArtifactIssue] = []
            for artifact_id, registration in catalog["artifacts"].items():
                if registration["project_id"] != normalized_id:
                    continue
                candidate = self.runtime_root / registration["path"]
                try:
                    path = self._contained_existing_file(candidate)
                    payload = self._read_payload(path)
                    validate_artifact_payload(payload)
                    self._validate_registered_payload_identity(payload, artifact_id, registration)
                    records.append(
                        self._record(
                            path,
                            payload,
                            project_id=normalized_id,
                            name=registration["name"],
                        )
                    )
                except Exception as exc:
                    issues.append(
                        ArtifactIssue(
                            path=Path(candidate), reason=self._safe_reason(exc)
                        )
                    )
            records.sort(
                key=lambda item: (item.created_at, item.artifact_id), reverse=True
            )
            issues.sort(key=lambda item: str(item.path))
            return ArtifactCatalog(records=tuple(records), issues=tuple(issues))

    def refresh(self, project_id: str) -> ArtifactCatalog:
        return self.discover(project_id)

    def list_metadata(
        self,
        project_id: str,
        *,
        cache: MutableMapping[str, Any] | None = None,
        force_refresh: bool = False,
    ) -> ArtifactMetadataCatalog:
        """List catalogue projections without touching any snapshot path.

        A caller-owned cache holds at most one project's listing. Only catalogue
        freshness is checked; missing/corrupt snapshots remain listed until an
        explicit strict operation inspects them.
        """
        normalized_id = self._project_id(project_id)
        identity = (_METADATA_CACHE_VERSION, str(self.runtime_root), normalized_id)
        with self._lock:
            if cache is not None and (force_refresh or cache.get("identity") != identity):
                cache.clear()
            before = self._catalog_metadata_signature()
            if (
                cache is not None and cache.get("identity") == identity
                and cache.get("signature") == before
                and isinstance(cache.get("result"), ArtifactMetadataCatalog)
            ):
                return cache["result"]
            if cache is not None:
                cache.clear()
            catalog = self._read_catalog()
            self._require_project(catalog, normalized_id)
            records: list[ArtifactListingRecord] = []
            issues: list[ArtifactIssue] = []
            for artifact_id, registration in catalog["artifacts"].items():
                if registration["project_id"] != normalized_id:
                    continue
                record, issue = self._metadata_record(artifact_id, registration)
                records.append(record)
                if issue is not None:
                    issues.append(issue)
            if self._catalog_metadata_signature() != before:
                raise ArtifactConflictError("Artifact catalogue changed while being read. Refresh and try again.")
            records.sort(
                key=lambda item: (item.created_at or item.registered_at, item.artifact_id),
                reverse=True,
            )
            result = ArtifactMetadataCatalog(
                records=tuple(records), issues=tuple(sorted(issues, key=lambda item: str(item.path)))
            )
            if cache is not None:
                cache.update(identity=identity, signature=before, result=result)
            return result

    def _catalog_metadata_signature(self) -> tuple[Any, ...]:
        if self.catalog_path.is_symlink():
            raise ArtifactPathError("Symbolic-link artifact project catalogs are not supported.")
        try:
            return self._summary_file_signature(self.catalog_path)
        except FileNotFoundError:
            return ("missing", str(self.catalog_path))

    def _metadata_record(
        self, artifact_id: str, registration: Mapping[str, Any]
    ) -> tuple[ArtifactListingRecord, ArtifactIssue | None]:
        path = self.runtime_root / registration["path"]  # lexical only; no resolve/stat
        notes: dict[str, Any] = {}
        issue = None
        try:
            if "display_metadata" not in registration:
                raise ArtifactValidationError("Saved display metadata is missing; repair checkpoint metadata to populate it.")
            notes = validate_display_metadata(registration["display_metadata"])
        except ArtifactValidationError as exc:
            issue = ArtifactIssue(path=path, reason=self._safe_reason(exc))
        return ArtifactListingRecord(
            artifact_id=artifact_id, project_id=registration["project_id"],
            name=registration["name"], path=path, registered_at=registration["registered_at"],
            checkpoint_sequence=registration.get("checkpoint_sequence"),
            checkpoint_request_id=registration.get("request_id"),
            source_run_id=notes.get("source_run_id"), created_at=notes.get("created_at"),
            status=notes.get("status"), schema_version=notes.get("schema_version"),
            checksum=notes.get("checksum"), checkpoint_origin_page=notes.get("origin_page"),
            includes_drafts=notes.get("includes_drafts"),
        ), issue

    def discover_cached(
        self,
        project_id: str,
        *,
        cache: MutableMapping[str, Any],
        force_refresh: bool = False,
    ) -> ArtifactCatalog:
        """Reuse display summaries, never payloads or authority to load a file.

        The caller owns this disposable, single-project cache. Strict discovery
        and load deliberately do not consult it. File signatures are only a
        freshness hint for the listing, not an integrity guarantee.
        """
        normalized_id = self._project_id(project_id)
        with self._lock:
            catalog = self._read_catalog()
            self._require_project(catalog, normalized_id)
            identity = (str(self.runtime_root), normalized_id)
            if cache.get("identity") != identity or force_refresh:
                cache.clear()
                cache.update(identity=identity, entries={})
            entries = cache["entries"]
            registrations = {
                artifact_id: registration
                for artifact_id, registration in catalog["artifacts"].items()
                if registration["project_id"] == normalized_id
            }
            for artifact_id in list(entries):
                if artifact_id not in registrations:
                    entries.pop(artifact_id)
            records: list[ArtifactRecord] = []
            issues: list[ArtifactIssue] = []
            for artifact_id, registration in registrations.items():
                candidate = self.runtime_root / registration["path"]
                signature = None
                path = None
                try:
                    path = self._contained_existing_file(candidate)
                    signature = self._summary_file_signature(path)
                    previous = entries.get(artifact_id)
                    if previous and previous["signature"] == signature:
                        result = previous["result"]
                    else:
                        entries.pop(artifact_id, None)
                        payload = self._read_payload(path)
                        validate_artifact_payload(payload)
                        self._validate_registered_payload_identity(payload, artifact_id, registration)
                        result = self._record(
                            path, payload, project_id=normalized_id,
                            name=registration["name"],
                        )
                        if self._summary_file_signature(path) != signature:
                            raise ArtifactPathError(
                                "Artifact changed while being inspected. Refresh and try again."
                            )
                        entries[artifact_id] = {"signature": signature, "result": result}
                    if isinstance(result, ArtifactRecord):
                        records.append(replace(result, name=registration["name"]))
                    else:
                        issues.append(result)
                except Exception as exc:
                    entries.pop(artifact_id, None)
                    issue = ArtifactIssue(path=Path(candidate), reason=self._safe_reason(exc))
                    issues.append(issue)
                    # Stable malformed content can be remembered. Missing paths,
                    # unstable files and transient OS/hydration failures cannot.
                    if (
                        signature is not None and path is not None
                        and isinstance(exc, ArtifactValidationError)
                        and not isinstance(exc.__cause__, OSError)
                    ):
                        try:
                            if self._summary_file_signature(path) == signature:
                                entries[artifact_id] = {"signature": signature, "result": issue}
                        except OSError:
                            pass
            records.sort(key=lambda item: (item.created_at, item.artifact_id), reverse=True)
            issues.sort(key=lambda item: str(item.path))
            return ArtifactCatalog(records=tuple(records), issues=tuple(issues))

    @staticmethod
    def _summary_file_signature(path: Path) -> tuple[Any, ...]:
        stat = path.stat()
        return (str(path), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns)

    def save(
        self,
        snapshot: ArtifactSnapshot,
        *,
        project_id: str,
        name: str,
    ) -> ArtifactRecord:
        if not isinstance(snapshot, ArtifactSnapshot):
            raise ArtifactValidationError("save() requires an ArtifactSnapshot.")
        normalized_id = self._project_id(project_id)
        normalized_name = self._name(name, label="Artifact name")
        source_run_id = validate_run_id(snapshot.source_run_id)
        status = str(snapshot.status or "").strip()
        if status not in ARTIFACT_STATUSES:
            raise ArtifactValidationError("Artifact status must be 'draft' or 'ready'.")
        sections = snapshot.sections()
        validate_snapshot_sections(sections)

        with self._catalog_transaction():
            catalog = self._read_catalog()
            project = self._require_project(catalog, normalized_id)
            self._assert_unique_artifact_name(
                catalog, normalized_id, normalized_name
            )
            artifact_id = str(uuid4())
            created_at = self._utc_now(microseconds=True)
            payload: dict[str, Any] = {
                "meta": {
                    "kind": ARTIFACT_KIND,
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "artifact_id": artifact_id,
                    "created_at": created_at,
                    "status": status,
                    "source_run_id": source_run_id,
                    "checksum": "0" * 64,
                },
                **sections,
            }
            payload["meta"]["checksum"] = payload_checksum(payload)
            validate_artifact_payload(payload)
            display_metadata = display_metadata_from_validated_payload(payload)

            target_dir = self._target_directory(source_run_id)
            target_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            target = target_dir / (
                f"{_ARTIFACT_FILE_PREFIXES[ARTIFACT_SCHEMA_VERSION]}"
                f"{timestamp}_{artifact_id}.json"
            )
            self._atomic_write_json(target, payload)
            resolved_target = target.resolve()
            relative_path = resolved_target.relative_to(self.runtime_root).as_posix()
            record = self._record(
                resolved_target, payload, project_id=normalized_id, name=normalized_name
            )
            now = self._utc_now()
            catalog["artifacts"][artifact_id] = {
                "project_id": normalized_id,
                "name": normalized_name,
                "registered_at": now,
                "path": relative_path,
                "display_metadata": display_metadata,
            }
            project["updated_at"] = now
            try:
                self._write_catalog(catalog)
            except Exception as catalog_error:
                try:
                    target.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    catalog_error.add_note(
                        "The unregistered artifact file could not be cleaned up: "
                        f"{cleanup_error}"
                    )
                raise
            return record

    def save_checkpoint(
        self,
        snapshot: ArtifactSnapshot,
        *,
        project_id: str,
        request_id: str,
        authoring: Mapping[str, Any],
        origin_page: str,
        capture_fingerprint: str,
        includes_drafts: bool,
    ) -> tuple[ArtifactRecord, int, bool]:
        """Commit one schema-version-2 checkpoint exactly once per request.

        Sequence allocation, the artifact file and its registration commit in
        one catalog transaction under the shared filesystem lock. A repeated
        ``request_id`` with the same capture fingerprint returns the committed
        record (``replayed=True``); a different fingerprint is a conflict.
        Returns ``(record, sequence, replayed)``.
        """

        if not isinstance(snapshot, ArtifactSnapshot):
            raise ArtifactValidationError(
                "save_checkpoint() requires an ArtifactSnapshot."
            )
        normalized_id = self._project_id(project_id)
        normalized_request = self._request_id(request_id)
        fingerprint = str(capture_fingerprint or "")
        if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
            raise ArtifactValidationError("Checkpoint capture fingerprint must be SHA-256.")
        origin = " ".join(str(origin_page or "").split())
        if not origin:
            raise ArtifactValidationError("Checkpoint origin page must be non-empty.")
        source_run_id = validate_run_id(snapshot.source_run_id)
        status = str(snapshot.status or "").strip()
        if status not in ARTIFACT_STATUSES:
            raise ArtifactValidationError("Artifact status must be 'draft' or 'ready'.")
        sections = snapshot.sections()
        validate_snapshot_sections(sections)
        envelope = validate_authoring_envelope(deepcopy(dict(authoring)))

        with self._catalog_transaction():
            catalog = self._read_catalog()
            project = self._require_project(catalog, normalized_id)
            for artifact_id, registration in catalog["artifacts"].items():
                if registration.get("request_id") != normalized_request:
                    continue
                if registration["project_id"] != normalized_id:
                    raise ArtifactConflictError(
                        "Checkpoint request belongs to a different project."
                    )
                path, payload = self._read_registered_payload_with_retry(
                    self.runtime_root / registration["path"]
                )
                validate_artifact_payload(payload)
                self._validate_registered_payload_identity(payload, artifact_id, registration)
                if payload.get("checkpoint", {}).get("capture_fingerprint") != fingerprint:
                    raise ArtifactConflictError(
                        "Checkpoint request was already committed with a different capture."
                    )
                record = self._record(
                    path, payload, project_id=normalized_id, name=registration["name"]
                )
                return record, int(payload["checkpoint"]["sequence"]), True

            created_at = self._utc_now(microseconds=True)
            high_water = int(project.get("checkpoint_high_water", 0))
            sequence = high_water + 1
            used_names = {
                registration["name"].casefold()
                for registration in catalog["artifacts"].values()
                if registration["project_id"] == normalized_id
            }
            for _attempt in range(_MAX_CHECKPOINT_NAME_ATTEMPTS):
                name = self._name(
                    format_checkpoint_name(sequence, origin, created_at),
                    label="Artifact name",
                )
                if name.casefold() not in used_names:
                    break
                # A custom title already uses this name: consume the number.
                sequence += 1
            else:  # pragma: no cover - would need a thousand colliding titles
                raise ArtifactConflictError("No free checkpoint name is available.")

            artifact_id = str(uuid4())
            payload: dict[str, Any] = {
                "meta": {
                    "kind": ARTIFACT_KIND,
                    "schema_version": ARTIFACT_CHECKPOINT_SCHEMA_VERSION,
                    "artifact_id": artifact_id,
                    "created_at": created_at,
                    "status": status,
                    "source_run_id": source_run_id,
                    "checksum": "0" * 64,
                },
                **sections,
                "checkpoint": {
                    "sequence": sequence,
                    "origin_page": origin[:_MAX_NAME_LENGTH],
                    "request_id": normalized_request,
                    "capture_fingerprint": fingerprint,
                    "includes_drafts": bool(includes_drafts),
                },
                "authoring": envelope,
            }
            payload["meta"]["checksum"] = payload_checksum(payload)
            validate_artifact_payload(payload)
            display_metadata = display_metadata_from_validated_payload(payload)

            target_dir = self._target_directory(source_run_id)
            target_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            target = target_dir / (
                f"{_ARTIFACT_FILE_PREFIXES[ARTIFACT_CHECKPOINT_SCHEMA_VERSION]}"
                f"{timestamp}_{artifact_id}.json"
            )
            self._atomic_write_json(target, payload)
            # Everything the receipt needs is computed before the commit, so
            # nothing after a durable catalog write can fail and invite a
            # duplicate save.
            resolved_target = target.resolve()
            relative_path = resolved_target.relative_to(self.runtime_root).as_posix()
            now = self._utc_now()
            record = self._record(
                resolved_target, payload, project_id=normalized_id, name=name
            )
            catalog["artifacts"][artifact_id] = {
                "project_id": normalized_id,
                "name": name,
                "registered_at": now,
                "path": relative_path,
                "checkpoint_sequence": sequence,
                "request_id": normalized_request,
                "display_metadata": display_metadata,
            }
            project["checkpoint_high_water"] = sequence
            project["updated_at"] = now
            try:
                self._write_catalog(catalog)
            except Exception as catalog_error:
                try:
                    target.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    catalog_error.add_note(
                        "The unregistered checkpoint file could not be cleaned up: "
                        f"{cleanup_error}"
                    )
                raise
            return record, sequence, False

    def load(self, artifact_id: str) -> LoadedArtifact:
        normalized_id = self._artifact_id(artifact_id)
        with self._lock:
            catalog = self._read_catalog()
            registration = catalog["artifacts"].get(normalized_id)
            if registration is None:
                raise ArtifactNotFoundError(f"Artifact not found: {normalized_id}")
            path, payload = self._read_registered_payload_with_retry(
                self.runtime_root / registration["path"]
            )
            validate_artifact_payload(payload)
            self._validate_registered_payload_identity(payload, normalized_id, registration)
            record = self._record(
                path,
                payload,
                project_id=registration["project_id"],
                name=registration["name"],
            )
            return LoadedArtifact(
                record=record,
                snapshot=ArtifactSnapshot.from_mapping(payload),
                # The reader parsed this object for this load. The snapshot
                # and both checkpoint fields own their own nested values.
                payload=payload,
                authoring=(
                    deepcopy(payload["authoring"]) if "authoring" in payload else None
                ),
                checkpoint=(
                    deepcopy(payload["checkpoint"]) if "checkpoint" in payload else None
                ),
            )

    def rename_artifact(self, artifact_id: str, name: str) -> ArtifactRecord:
        normalized_id = self._artifact_id(artifact_id)
        normalized_name = self._name(name, label="Artifact name")
        with self._catalog_transaction():
            catalog = self._read_catalog()
            registration = catalog["artifacts"].get(normalized_id)
            if registration is None:
                raise ArtifactNotFoundError(f"Artifact not found: {normalized_id}")
            project_id = registration["project_id"]
            self._assert_unique_artifact_name(
                catalog,
                project_id,
                normalized_name,
                excluding=normalized_id,
            )
            path = self._contained_existing_file(
                self.runtime_root / registration["path"]
            )
            payload = self._read_payload(path)
            validate_artifact_payload(payload)
            self._validate_registered_payload_identity(payload, normalized_id, registration)
            record = self._record(path, payload, project_id=project_id, name=normalized_name)
            registration["name"] = normalized_name
            catalog["projects"][project_id]["updated_at"] = self._utc_now()
            self._write_catalog(catalog)
            return record

    def rename_artifact_metadata(
        self, artifact_id: str, name: str, *, expected_project_id: str | None = None
    ) -> ArtifactListingRecord:
        """Rename the authoritative registration without touching its snapshot."""
        normalized_id = self._artifact_id(artifact_id)
        normalized_name = self._name(name, label="Artifact name")
        with self._catalog_transaction():
            catalog = self._read_catalog()
            registration = self._require_registration(catalog, normalized_id, expected_project_id)
            project_id = registration["project_id"]
            self._assert_unique_artifact_name(catalog, project_id, normalized_name, excluding=normalized_id)
            registration["name"] = normalized_name
            catalog["projects"][project_id]["updated_at"] = self._utc_now()
            record, _issue = self._metadata_record(normalized_id, registration)
            self._write_catalog(catalog)
            return record

    def repair_metadata(self, project_id: str) -> ArtifactMetadataRepairResult:
        """Strictly rebuild this project's notes, backing up before publication.

        Invalid snapshots are reported without modifying them. A repeated repair
        with no changed projections does not write a catalogue or another backup.
        """
        normalized_id = self._project_id(project_id)
        with self._catalog_transaction():
            original = self._read_catalog_document()
            catalog = self._validate_catalog(original)
            self._require_project(catalog, normalized_id)
            updated = 0
            issues: list[ArtifactIssue] = []
            for artifact_id, registration in catalog["artifacts"].items():
                if registration["project_id"] != normalized_id:
                    continue
                candidate = self.runtime_root / registration["path"]
                try:
                    _path, payload = self._read_registered_payload_with_retry(candidate)
                    validate_artifact_payload(payload)
                    self._validate_registered_payload_identity(payload, artifact_id, registration)
                    notes = display_metadata_from_validated_payload(payload)
                    try:
                        existing_notes = validate_display_metadata(registration.get("display_metadata"))
                    except ArtifactValidationError:
                        existing_notes = None
                    if existing_notes != notes:
                        registration["display_metadata"] = notes
                        updated += 1
                except Exception as exc:
                    issues.append(ArtifactIssue(path=candidate, reason=self._safe_reason(exc)))
            backup_path = None
            if updated:
                backup_dir = self.runtime_root / ".artifact_metadata_backups"
                if backup_dir.is_symlink():
                    raise ArtifactPathError("Symbolic-link metadata backup directories are not supported.")
                self._assert_contained(backup_dir.resolve())
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup_path = backup_dir / f"artifact_projects_{uuid4().hex}.json"
                self._write_new_json(backup_path, original)
                self._write_catalog(catalog)
            return ArtifactMetadataRepairResult(
                updated_count=updated,
                issues=tuple(sorted(issues, key=lambda item: str(item.path))),
                backup_path=backup_path,
            )

    def export_compatibility(self, destination: str | Path) -> Path:
        """Export the latest catalogue with only display notes removed.

        Never overwrites an existing file. Inside the runtime root, only a new
        top-level export is permitted, keeping all registered snapshot locations
        and internal backup directories out of reach.
        """
        candidate = Path(destination).expanduser()
        if candidate.is_symlink():
            raise ArtifactPathError("Compatibility export destination must not be a symbolic link.")
        target = candidate.resolve()
        if (
            target == self.catalog_path or target.suffix != ".json"
            or (target.is_relative_to(self.runtime_root) and target.parent != self.runtime_root)
            or not target.parent.is_dir()
        ):
            raise ArtifactPathError("Compatibility export requires a new .json file outside snapshot directories.")
        with self._catalog_transaction():
            original = self._read_catalog_document()
            self._validate_catalog(original)
            export = deepcopy(original)
            for registration in export["artifacts"].values():
                registration.pop("display_metadata", None)
            self._write_new_json(target, export)
        return target

    def delete_artifact(self, artifact_id: str, *, expected_project_id: str | None = None) -> None:
        normalized_id = self._artifact_id(artifact_id)
        with self._catalog_transaction():
            catalog = self._read_catalog()
            self._require_registration(catalog, normalized_id, expected_project_id)
            self._delete_registrations(catalog, artifact_ids=[normalized_id])

    def _delete_registrations(
        self,
        catalog: dict[str, Any],
        *,
        artifact_ids: list[str],
        project_id: str | None = None,
    ) -> None:
        original = deepcopy(catalog)
        staged: list[tuple[Path, Path]] = []
        try:
            for artifact_id in artifact_ids:
                registration = catalog["artifacts"][artifact_id]
                candidate = self.runtime_root / registration["path"]
                # Validate ancestors even when the leaf is missing: an escaping
                # symlink must not bypass containment via the absence shortcut.
                self._assert_contained(candidate.resolve())
                if not candidate.exists() and not candidate.is_symlink():
                    catalog["artifacts"].pop(artifact_id)
                    continue
                source = self._contained_existing_file(candidate)
                temporary = source.with_name(
                    f".{source.name}.{uuid4().hex}.deleting"
                )
                self._assert_contained(temporary.resolve())
                os.replace(source, temporary)
                staged.append((source, temporary))
                catalog["artifacts"].pop(artifact_id)
            if project_id is not None:
                catalog["projects"].pop(project_id)
            else:
                touched_projects = {
                    original["artifacts"][artifact_id]["project_id"]
                    for artifact_id in artifact_ids
                }
                now = self._utc_now()
                for touched_project in touched_projects:
                    if touched_project in catalog["projects"]:
                        catalog["projects"][touched_project]["updated_at"] = now
            self._write_catalog(catalog)
        except Exception as error:
            # Publication has not completed. The durable catalogue is unchanged;
            # restore staged files without rewriting/resurrecting registrations.
            for source, temporary in reversed(staged):
                if temporary.exists() and not source.exists():
                    try:
                        os.replace(temporary, source)
                    except OSError as restore_error:
                        error.add_note(f"Staged artifact could not be restored: {temporary}: {restore_error}")
            raise

        # Publication is the commit point. Cleanup failures cannot roll it back.
        cleanup_failures: list[Path] = []
        first_error = None
        for _source, temporary in staged:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as exc:
                cleanup_failures.append(temporary)
                first_error = first_error or exc
        if cleanup_failures:
            raise ArtifactCleanupError(tuple(cleanup_failures)) from first_error

    def _read_catalog(self) -> dict[str, Any]:
        return self._validate_catalog(self._read_catalog_document())

    def _read_catalog_document(self) -> Any:
        if self.catalog_path.is_symlink():
            raise ArtifactPathError(
                "Symbolic-link artifact project catalogs are not supported."
            )
        if not self.catalog_path.is_file():
            return {
                "kind": _CATALOG_KIND,
                "projects": {},
                "artifacts": {},
            }
        try:
            value = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArtifactCorruptError("Artifact project catalog is invalid JSON.") from exc
        return value

    def _validate_catalog(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict) or value.get("kind") != _CATALOG_KIND:
            raise ArtifactValidationError("Artifact project catalog kind is invalid.")
        if set(value) != {"kind", "projects", "artifacts"}:
            raise ArtifactValidationError("Artifact project catalog fields are invalid.")
        raw_projects = value.get("projects")
        raw_artifacts = value.get("artifacts")
        if not isinstance(raw_projects, dict) or not isinstance(raw_artifacts, dict):
            raise ArtifactValidationError(
                "Artifact project catalog collections must be objects."
            )

        projects: dict[str, dict[str, Any]] = {}
        project_names: set[str] = set()
        for raw_id, raw_project in raw_projects.items():
            project_id = self._project_id(raw_id)
            if project_id in projects:
                raise ArtifactConflictError("Duplicate canonical project identity.")
            if not isinstance(raw_project, Mapping) or not (
                _PROJECT_REQUIRED_FIELDS
                <= set(raw_project)
                <= _PROJECT_REQUIRED_FIELDS | _PROJECT_OPTIONAL_FIELDS
            ):
                raise ArtifactValidationError("Artifact project record is invalid.")
            name = self._name(raw_project.get("name"), label="Project name")
            folded = name.casefold()
            if folded in project_names:
                raise ArtifactConflictError("Project names must be unique.")
            project_names.add(folded)
            projects[project_id] = {
                "name": name,
                "created_at": self._timestamp(raw_project.get("created_at")),
                "updated_at": self._timestamp(raw_project.get("updated_at")),
            }
            if "checkpoint_high_water" in raw_project:
                projects[project_id]["checkpoint_high_water"] = self._sequence(
                    raw_project["checkpoint_high_water"], minimum=0
                )

        artifacts: dict[str, dict[str, Any]] = {}
        names_by_project: dict[str, set[str]] = {}
        request_ids: set[str] = set()
        sequences_by_project: dict[str, set[int]] = {}
        registered_paths: set[str] = set()
        for raw_id, raw_registration in raw_artifacts.items():
            artifact_id = self._artifact_id(raw_id)
            if artifact_id in artifacts:
                raise ArtifactConflictError("Duplicate canonical artifact identity.")
            if not isinstance(raw_registration, Mapping) or not (
                _REGISTRATION_REQUIRED_FIELDS
                <= set(raw_registration)
                <= _REGISTRATION_REQUIRED_FIELDS | _REGISTRATION_OPTIONAL_FIELDS
            ):
                raise ArtifactValidationError("Artifact registration is invalid.")
            project_id = self._project_id(raw_registration.get("project_id"))
            if project_id not in projects:
                raise ArtifactValidationError(
                    "Artifact registration references an unknown project."
                )
            name = self._name(raw_registration.get("name"), label="Artifact name")
            used = names_by_project.setdefault(project_id, set())
            if name.casefold() in used:
                raise ArtifactConflictError(
                    "Artifact names must be unique within a project."
                )
            used.add(name.casefold())
            artifacts[artifact_id] = {
                "project_id": project_id,
                "name": name,
                "registered_at": self._timestamp(
                    raw_registration.get("registered_at")
                ),
                "path": self._relative_path(raw_registration.get("path")),
            }
            relative_path = artifacts[artifact_id]["path"]
            if relative_path in registered_paths:
                raise ArtifactConflictError("Artifact registrations must have unique paths.")
            registered_paths.add(relative_path)
            if not PurePosixPath(relative_path).name.endswith(f"_{artifact_id}.json"):
                raise ArtifactValidationError("Artifact registration path does not match its identity.")
            # Notes are an independent display projection. Keep malformed or
            # missing legacy notes through unrelated catalogue transactions;
            # new Save/repair notes pass strict validation before publication.
            if "display_metadata" in raw_registration:
                artifacts[artifact_id]["display_metadata"] = deepcopy(
                    raw_registration["display_metadata"]
                )
            if "checkpoint_sequence" in raw_registration:
                sequence = self._sequence(
                    raw_registration["checkpoint_sequence"], minimum=1
                )
                high_water = projects[project_id].get("checkpoint_high_water", 0)
                if sequence > high_water:
                    raise ArtifactValidationError(
                        "Checkpoint sequence exceeds the project high-water mark."
                    )
                used_sequences = sequences_by_project.setdefault(project_id, set())
                if sequence in used_sequences:
                    raise ArtifactConflictError("Checkpoint sequences must be unique within a project.")
                used_sequences.add(sequence)
                artifacts[artifact_id]["checkpoint_sequence"] = sequence
            if "request_id" in raw_registration:
                request_id = self._request_id(raw_registration["request_id"])
                if request_id in request_ids:
                    raise ArtifactConflictError(
                        "Checkpoint request IDs must be unique across the catalogue."
                    )
                request_ids.add(request_id)
                artifacts[artifact_id]["request_id"] = request_id
        return {"kind": _CATALOG_KIND, "projects": projects, "artifacts": artifacts}

    def _write_catalog(self, catalog: Mapping[str, Any]) -> None:
        validated = self._validate_catalog(deepcopy(dict(catalog)))
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self._atomic_write_json(self.catalog_path, validated)

    @staticmethod
    def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
        """Atomically publish a new export/backup, never replace another file."""
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        temporary = None
        publication_error = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, path)  # exclusive publication, unlike os.replace
        except BaseException as exc:
            publication_error = exc
            raise
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    if publication_error is not None:
                        publication_error.add_note(
                            f"Export/backup temporary cleanup failed: {temporary}: {cleanup_error}"
                        )
                    # The new file, if published, is already committed. Keep
                    # its result and leave the identifiable .tmp for cleanup.

    @staticmethod
    def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_name = handle.name
                handle.write(serialized)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except Exception:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _target_directory(self, run_id: str) -> Path:
        candidate = (self.runtime_root / run_id / "artifacts").resolve()
        self._assert_contained(candidate)
        return candidate

    def _assert_contained(self, path: Path) -> None:
        try:
            path.relative_to(self.runtime_root)
        except ValueError as exc:
            raise ArtifactPathError(
                "Artifact path escapes the configured runtime repository."
            ) from exc

    def _contained_existing_file(self, path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_symlink():
            raise ArtifactPathError("Symbolic-link artifacts are not supported.")
        resolved = candidate.resolve()
        self._assert_contained(resolved)
        if not resolved.is_file():
            raise ArtifactPathError("Artifact file does not exist.")
        return resolved

    _PAYLOAD_READ_ATTEMPTS = 3
    _PAYLOAD_READ_RETRY_DELAY_SECONDS = 0.25

    def _read_registered_payload_with_retry(
        self, candidate: str | Path
    ) -> tuple[Path, dict[str, Any]]:
        """Read a registered artifact payload, retrying transient OS errors.

        Cloud-sync file providers (e.g. OneDrive files-on-demand) can fail the
        first read of a file while hydrating it; a bounded retry rides that out.
        Genuine corruption (invalid JSON/UTF-8) is never retried.
        """

        last_error: ArtifactCorruptError | None = None
        for attempt in range(self._PAYLOAD_READ_ATTEMPTS):
            try:
                path = self._contained_existing_file(candidate)
                return path, self._read_payload(path)
            except ArtifactCorruptError as exc:
                if not isinstance(exc.__cause__, OSError):
                    raise
                last_error = exc
                if attempt + 1 < self._PAYLOAD_READ_ATTEMPTS:
                    time.sleep(self._PAYLOAD_READ_RETRY_DELAY_SECONDS)
        assert last_error is not None  # pragma: no cover - loop always sets it
        raise last_error

    @staticmethod
    def _read_payload(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArtifactCorruptError("Artifact file is not valid UTF-8 JSON.") from exc
        if not isinstance(value, dict):
            raise ArtifactCorruptError("Artifact payload must be a JSON object.")
        return value

    @staticmethod
    def _record(
        path: Path,
        payload: dict[str, Any],
        *,
        project_id: str,
        name: str,
    ) -> ArtifactRecord:
        meta = payload["meta"]
        checkpoint = payload.get("checkpoint")
        checkpoint = checkpoint if isinstance(checkpoint, Mapping) else None
        return ArtifactRecord(
            artifact_id=str(meta["artifact_id"]),
            project_id=project_id,
            name=name,
            source_run_id=str(meta["source_run_id"]),
            created_at=str(meta["created_at"]),
            status=str(meta["status"]),
            schema_version=int(meta["schema_version"]),
            checksum=str(meta["checksum"]),
            path=path,
            checkpoint_sequence=(
                int(checkpoint["sequence"]) if checkpoint is not None else None
            ),
            checkpoint_request_id=(
                str(checkpoint["request_id"]) if checkpoint is not None else None
            ),
            checkpoint_origin_page=(
                str(checkpoint["origin_page"]) if checkpoint is not None else None
            ),
            includes_drafts=(
                bool(checkpoint["includes_drafts"]) if checkpoint is not None else False
            ),
        )

    @staticmethod
    def _name(value: Any, *, label: str) -> str:
        if not isinstance(value, str):
            raise ArtifactNameValidationError(f"{label} must be a string.")
        normalized = " ".join(value.split())
        if not normalized:
            raise ArtifactNameValidationError(f"{label} must be non-empty.")
        if len(normalized) > _MAX_NAME_LENGTH:
            raise ArtifactNameValidationError(
                f"{label} must be {_MAX_NAME_LENGTH} characters or fewer."
            )
        return normalized

    @staticmethod
    def _project_id(value: Any) -> str:
        try:
            return str(UUID(str(value or "").strip()))
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError("Project ID must be a UUID.") from exc

    @staticmethod
    def _artifact_id(value: Any) -> str:
        try:
            return str(UUID(str(value or "").strip()))
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError("Artifact ID must be a UUID.") from exc

    @staticmethod
    def _timestamp(value: Any) -> str:
        text = str(value or "").strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ArtifactValidationError("Catalog timestamp is invalid.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(None):
            raise ArtifactValidationError("Catalog timestamp must be UTC.")
        return text

    @staticmethod
    def _relative_path(value: Any) -> str:
        text = str(value or "").replace("\\", "/").strip()
        path = PurePosixPath(text)
        if (
            not text
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ArtifactPathError("Artifact catalog path is unsafe.")
        if (
            len(path.parts) != 3
            or path.parts[1] != "artifacts"
            or not path.name.startswith(tuple(_ARTIFACT_FILE_PREFIXES.values()))
            or path.suffix != ".json"
        ):
            raise ArtifactPathError(
                "Artifact catalog path must reference a v1 or v2 run artifact."
            )
        validate_run_id(path.parts[0])
        return path.as_posix()

    @staticmethod
    def _sequence(value: Any, *, minimum: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ArtifactValidationError("Catalog checkpoint sequence is invalid.")
        return value

    @staticmethod
    def _request_id(value: Any) -> str:
        try:
            return str(UUID(str(value or "").strip()))
        except (TypeError, ValueError) as exc:
            raise ArtifactValidationError("Checkpoint request ID must be a UUID.") from exc

    @staticmethod
    def _utc_now(*, microseconds: bool = False) -> str:
        timespec = "microseconds" if microseconds else "seconds"
        return datetime.now(timezone.utc).isoformat(timespec=timespec).replace(
            "+00:00", "Z"
        )

    @staticmethod
    def _require_project(
        catalog: Mapping[str, Any], project_id: str
    ) -> dict[str, str]:
        project = catalog["projects"].get(project_id)
        if project is None:
            raise ArtifactProjectNotFoundError(f"Project not found: {project_id}")
        return project

    def _require_registration(
        self, catalog: Mapping[str, Any], artifact_id: str, expected_project_id: str | None
    ) -> dict[str, Any]:
        registration = catalog["artifacts"].get(artifact_id)
        if registration is None:
            raise ArtifactNotFoundError(f"Artifact not found: {artifact_id}")
        if expected_project_id is not None and registration["project_id"] != self._project_id(expected_project_id):
            raise ArtifactConflictError("The artifact belongs to a different project.")
        return registration

    def _validate_registered_payload_identity(
        self, payload: Mapping[str, Any], artifact_id: str, registration: Mapping[str, Any]
    ) -> None:
        if self._artifact_id(payload["meta"]["artifact_id"]) != artifact_id:
            raise ArtifactValidationError("Artifact catalog identity does not match its payload.")
        relative_path = PurePosixPath(registration["path"])
        if payload["meta"]["source_run_id"] != relative_path.parts[0]:
            raise ArtifactValidationError("Artifact source run does not match its registration path.")
        if not relative_path.name.startswith(_ARTIFACT_FILE_PREFIXES[payload["meta"]["schema_version"]]):
            raise ArtifactValidationError("Artifact schema does not match its registration path.")
        checkpoint = payload.get("checkpoint", {})
        if (
            "checkpoint_sequence" in registration
            and checkpoint.get("sequence") != registration["checkpoint_sequence"]
        ):
            raise ArtifactValidationError("Artifact checkpoint sequence does not match its registration.")
        if (
            "request_id" in registration
            and self._request_id(checkpoint.get("request_id")) != registration["request_id"]
        ):
            raise ArtifactValidationError("Artifact checkpoint request does not match its registration.")

    @staticmethod
    def _assert_unique_project_name(
        catalog: Mapping[str, Any], name: str, *, excluding: str | None = None
    ) -> None:
        for project_id, project in catalog["projects"].items():
            if project_id != excluding and project["name"].casefold() == name.casefold():
                raise ArtifactConflictError(f"Project name already exists: {name}")

    @staticmethod
    def _assert_unique_artifact_name(
        catalog: Mapping[str, Any],
        project_id: str,
        name: str,
        *,
        excluding: str | None = None,
    ) -> None:
        for artifact_id, registration in catalog["artifacts"].items():
            if (
                artifact_id != excluding
                and registration["project_id"] == project_id
                and registration["name"].casefold() == name.casefold()
            ):
                raise ArtifactConflictError(f"Artifact name already exists: {name}")

    @staticmethod
    def _safe_reason(exc: Exception) -> str:
        if isinstance(exc, (ArtifactValidationError, ArtifactPathError)):
            return str(exc)
        return "Artifact could not be inspected."
