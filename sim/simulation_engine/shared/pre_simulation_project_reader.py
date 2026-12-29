"""Read-only access to canonical pre-simulation Network publications.

The Simulation Engine deliberately does not import the pre-simulation Python
package.  This module implements the small, stable publication contract needed
to discover and load ``unified_network`` artifacts without creating project
directories, updating checkpoints, or appending project events.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import stat
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, MutableMapping

from shared_json_io import JsonIOError, load_json, resolve_json_path


PROJECT_ROOT_ENV = "PRE_SIMULATION_PROJECT_ROOT"
PROJECT_SCHEMA_VERSION = "pre_simulation_project.v1"
PUBLICATION_SCHEMA_VERSION = "pre_simulation_publication.v1"
NETWORK_SUBSYSTEM = "network_builder"
UNIFIED_NETWORK_ARTIFACT_KEY = "unified_network"

_PROJECT_DIR = re.compile(r"^project_([1-9][0-9]*)$")
_SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_METADATA_CACHE_VERSION = "network_publication_metadata.v1"
logger = logging.getLogger(__name__)


class ProjectPublicationReadError(RuntimeError):
    """Raised when a project publication cannot be trusted or loaded."""


@dataclass(frozen=True, slots=True)
class NetworkPublication:
    """Checked manifest metadata; listing does not establish payload validity.

    On metadata listings, artifact_path is a lexical reference, not a resolved
    or existence-checked file. Strict Load returns its validated physical path.
    """

    project_id: str
    project_name: str
    revision: int
    published_at: str
    publication_fingerprint: str
    artifact_sha256: str
    artifact_path: Path
    summary: dict[str, Any]

    @property
    def agent_count(self) -> int:
        value = self.summary.get("agent_count", 0)
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0

    @property
    def pathways_included(self) -> bool:
        return bool(self.summary.get("pathways_included", False))

    @property
    def option_label(self) -> str:
        return (
            f"Project {self.project_id} — {self.project_name} "
            f"· Network r{self.revision}"
        )


@dataclass(frozen=True, slots=True)
class LoadedNetworkPublication:
    """A validated publication plus its detached unified JSON payload."""

    publication: NetworkPublication
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ProjectPublicationIssue:
    """A project excluded from the available-publication catalog."""

    project_id: str | None
    project_label: str
    reason: str


@dataclass(frozen=True, slots=True)
class NetworkPublicationCatalog:
    """Available Network publications and isolated discovery failures."""

    project_root: Path
    publications: tuple[NetworkPublication, ...]
    issues: tuple[ProjectPublicationIssue, ...]


@dataclass(frozen=True, slots=True)
class _NetworkPublicationMetadata:
    publication: NetworkPublication
    builder_dir: Path
    manifest: dict[str, Any]


def resolve_project_root(root_dir: str | Path | None = None) -> Path:
    """Return the configured project root without creating it."""

    if root_dir is not None:
        return Path(root_dir).expanduser().resolve()
    configured = str(os.environ.get(PROJECT_ROOT_ENV, "") or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[3]
    return (repository_root / "presim" / "pre_simulation_projects").resolve()


def discover_network_publications(
    root_dir: str | Path | None = None,
) -> NetworkPublicationCatalog:
    """Discover valid, active Network publications without mutating the root."""

    project_root = resolve_project_root(root_dir)
    if not project_root.is_dir():
        return NetworkPublicationCatalog(
            project_root=project_root,
            publications=(),
            issues=(),
        )

    publications: list[NetworkPublication] = []
    issues: list[ProjectPublicationIssue] = []
    try:
        candidates = sorted(
            (
                path
                for path in project_root.iterdir()
                if _PROJECT_DIR.fullmatch(path.name)
            ),
            key=lambda path: int(_PROJECT_DIR.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
        )
    except OSError as exc:
        return NetworkPublicationCatalog(
            project_root=project_root,
            publications=(),
            issues=(
                ProjectPublicationIssue(
                    project_id=None,
                    project_label="Project root",
                    reason=f"Project directory cannot be read: {exc}",
                ),
            ),
        )
    for project_dir in candidates:
        match = _PROJECT_DIR.fullmatch(project_dir.name)
        directory_project_id = match.group(1) if match else None
        label = f"Project {directory_project_id}" if directory_project_id else project_dir.name
        try:
            loaded = _load_network_publication_from_directory(
                project_root,
                project_dir,
                expected_project_id=directory_project_id,
            )
        except ProjectPublicationReadError as exc:
            issues.append(
                ProjectPublicationIssue(
                    project_id=directory_project_id,
                    project_label=label,
                    reason=str(exc),
                )
            )
            continue
        publications.append(loaded.publication)

    return NetworkPublicationCatalog(
        project_root=project_root,
        publications=tuple(
            sorted(publications, key=lambda item: int(item.project_id))
        ),
        issues=tuple(issues),
    )


def discover_network_publications_cached(
    root_dir: str | Path | None = None,
    *,
    cache: MutableMapping[str, Any],
    force_refresh: bool = False,
) -> NetworkPublicationCatalog:
    """Discover publications, reusing summaries whose files are unchanged.

    The caller owns this disposable cache; it holds one project-root context
    with ``NetworkPublication``/``ProjectPublicationIssue`` summaries and the
    file signatures each validation depended on, never payloads. Signatures
    are only a freshness hint for the listing, not an integrity guarantee:
    strict discovery and ``load_network_publication`` never consult them.
    """

    project_root = resolve_project_root(root_dir)
    context = str(project_root)
    if force_refresh or cache.get("context") != context or not isinstance(cache.get("entries"), dict):
        cache.clear()
        cache.update(context=context, entries={})
    entries: dict[str, dict[str, Any]] = cache["entries"]
    if not project_root.is_dir():
        entries.clear()
        return NetworkPublicationCatalog(
            project_root=project_root,
            publications=(),
            issues=(),
        )
    try:
        candidates = sorted(
            (
                path
                for path in project_root.iterdir()
                if _PROJECT_DIR.fullmatch(path.name)
            ),
            key=lambda path: int(_PROJECT_DIR.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
        )
    except OSError as exc:
        entries.clear()
        return NetworkPublicationCatalog(
            project_root=project_root,
            publications=(),
            issues=(
                ProjectPublicationIssue(
                    project_id=None,
                    project_label="Project root",
                    reason=f"Project directory cannot be read: {exc}",
                ),
            ),
        )
    candidate_names = {path.name for path in candidates}
    for name in list(entries):
        if name not in candidate_names:
            entries.pop(name)

    publications: list[NetworkPublication] = []
    issues: list[ProjectPublicationIssue] = []
    for project_dir in candidates:
        previous = entries.get(project_dir.name)
        if _cached_entry_reusable(previous):
            result = previous["result"]
        else:
            entries.pop(project_dir.name, None)
            result = _inspect_publication_candidate(
                project_root,
                project_dir,
                entries,
            )
        if isinstance(result, NetworkPublication):
            publications.append(result)
        elif isinstance(result, ProjectPublicationIssue):
            issues.append(result)
        else:
            entries.pop(project_dir.name, None)
            issues.append(_unexpected_discovery_issue(project_dir, result))

    return NetworkPublicationCatalog(
        project_root=project_root,
        publications=tuple(
            sorted(publications, key=lambda item: int(item.project_id))
        ),
        issues=tuple(issues),
    )


def list_network_publication_metadata(
    root_dir: str | Path | None = None,
    *,
    cache: MutableMapping[str, Any] | None = None,
    force_refresh: bool = False,
) -> NetworkPublicationCatalog:
    """Read only project records/manifests; never inspect their output paths."""
    project_root = resolve_project_root(root_dir)
    holder = {} if cache is None else cache
    context = (_METADATA_CACHE_VERSION, str(project_root))
    if force_refresh or holder.get("context") != context or not isinstance(holder.get("entries"), dict):
        holder.clear()
        holder.update(context=context, entries={})
    entries = holder["entries"]
    if not project_root.is_dir():
        entries.clear()
        return NetworkPublicationCatalog(project_root=project_root, publications=(), issues=())
    try:
        candidates = sorted(
            (path for path in project_root.iterdir() if _PROJECT_DIR.fullmatch(path.name)),
            key=lambda path: int(_PROJECT_DIR.fullmatch(path.name).group(1)),
        )
    except OSError as exc:
        entries.clear()
        return NetworkPublicationCatalog(
            project_root=project_root, publications=(),
            issues=(ProjectPublicationIssue(None, "Project root", f"Project directory cannot be read: {exc}"),),
        )
    candidate_names = {path.name for path in candidates}
    for name in list(entries):
        if name not in candidate_names:
            entries.pop(name)
    publications: list[NetworkPublication] = []
    issues: list[ProjectPublicationIssue] = []
    for project_dir in candidates:
        previous = entries.get(project_dir.name)
        if _cached_entry_reusable(previous):
            result = previous["result"]
        else:
            entries.pop(project_dir.name, None)
            result = _inspect_publication_metadata_candidate(project_root, project_dir, entries)
        if isinstance(result, NetworkPublication):
            publications.append(result)
        elif isinstance(result, ProjectPublicationIssue):
            issues.append(result)
        else:
            entries.pop(project_dir.name, None)
            issues.append(_unexpected_discovery_issue(project_dir, result))
    return NetworkPublicationCatalog(
        project_root=project_root,
        publications=tuple(sorted(publications, key=lambda item: int(item.project_id))),
        issues=tuple(issues),
    )


def _inspect_publication_metadata_candidate(
    project_root: Path, project_dir: Path, entries: dict[str, Any]
) -> NetworkPublication | ProjectPublicationIssue:
    project_id = _PROJECT_DIR.fullmatch(project_dir.name).group(1)
    dependencies = _DependencyRecorder()
    reusable = True
    try:
        result = _read_network_publication_metadata(
            project_root, project_dir, expected_project_id=project_id, dependencies=dependencies
        ).publication
    except (ProjectPublicationReadError, OSError) as exc:
        result = ProjectPublicationIssue(project_id, f"Project {project_id}", str(exc))
        reusable = not _is_transient_read_failure(exc)
    stable = dependencies.stable()
    if not stable:
        return ProjectPublicationIssue(
            project_id, f"Project {project_id}",
            "Project/publication metadata changed or could not be inspected consistently. Refresh and try again.",
        )
    if reusable:
        entries[project_dir.name] = {"dependencies": dependencies.signatures, "result": result}
    return result


def _inspect_publication_candidate(
    project_root: Path,
    project_dir: Path,
    entries: dict[str, dict[str, Any]],
) -> NetworkPublication | ProjectPublicationIssue:
    match = _PROJECT_DIR.fullmatch(project_dir.name)
    directory_project_id = match.group(1) if match else None
    label = f"Project {directory_project_id}" if directory_project_id else project_dir.name
    dependencies = _DependencyRecorder()
    result: NetworkPublication | ProjectPublicationIssue
    try:
        result, _ = _validate_network_publication_directory(
            project_root,
            project_dir,
            expected_project_id=directory_project_id,
            dependencies=dependencies,
        )
        reusable = True
    except ProjectPublicationReadError as exc:
        result = ProjectPublicationIssue(
            project_id=directory_project_id,
            project_label=label,
            reason=str(exc),
        )
        # Stable validation failures recover once a dependency changes;
        # transient I/O failures are retried on the next listing.
        reusable = not _is_transient_read_failure(exc)
    if reusable and dependencies.stable():
        entries[project_dir.name] = {
            "dependencies": dependencies.signatures,
            "result": result,
        }
    return result


def load_network_publication(
    project_id: str | int,
    root_dir: str | Path | None = None,
    *,
    expected_revision: int | None = None,
    expected_fingerprint: str | None = None,
    expected_root: str | Path | None = None,
) -> LoadedNetworkPublication:
    """Strictly load a selected publication and reject changes before returning.

    expected_root is the immutable absolute resolved path captured at listing;
    it is compared lexically, never resolved again through a changed symlink.
    """

    normalized_project_id = _normalize_project_id(project_id)
    project_root = resolve_project_root(root_dir)
    if expected_root is not None:
        selected_root = Path(expected_root).expanduser()
        if not selected_root.is_absolute():
            raise ProjectPublicationReadError("Selected publication root must be an absolute path.")
        selected_root = Path(os.path.normpath(str(selected_root)))
        if project_root != selected_root:
            raise ProjectPublicationReadError("Selected publication root changed. Refresh and select again.")
    if not project_root.is_dir():
        raise ProjectPublicationReadError(
            f"Project root does not exist: {project_root}"
        )
    return _load_network_publication_from_directory(
        project_root,
        project_root / f"project_{normalized_project_id}",
        expected_project_id=normalized_project_id,
        expected_revision=expected_revision,
        expected_fingerprint=expected_fingerprint,
    )


def _load_network_publication_from_directory(
    project_root: Path,
    project_dir: Path,
    *,
    expected_project_id: str | None,
    expected_revision: int | None = None,
    expected_fingerprint: str | None = None,
) -> LoadedNetworkPublication:
    dependencies = _DependencyRecorder()
    metadata_dependencies = _DependencyRecorder()
    publication, unified_payload = _validate_network_publication_directory(
        project_root,
        project_dir,
        expected_project_id=expected_project_id,
        dependencies=dependencies,
        metadata_dependencies=metadata_dependencies,
        expected_revision=expected_revision,
        expected_fingerprint=expected_fingerprint,
    )
    detached = _json_copy(unified_payload, label="Unified network artifact")
    final_dependencies = _DependencyRecorder()
    fresh = _read_network_publication_metadata(
        project_root, project_dir, expected_project_id=expected_project_id,
        dependencies=final_dependencies,
    ).publication
    if (
        fresh.revision != publication.revision
        or fresh.publication_fingerprint != publication.publication_fingerprint
        or not metadata_dependencies.stable()
        or not final_dependencies.stable()
        or not dependencies.stable()
    ):
        raise ProjectPublicationReadError("Publication changed while loading. Refresh and select again.")
    return LoadedNetworkPublication(
        publication=publication,
        payload=detached,
    )


def _read_network_publication_metadata(
    project_root: Path,
    project_dir: Path,
    *,
    expected_project_id: str | None,
    dependencies: _DependencyRecorder | None = None,
) -> _NetworkPublicationMetadata:
    """Check project/manifest metadata, stopping before any output access."""

    record = dependencies.record if dependencies is not None else _ignore_dependency
    project_root = project_root.resolve()
    record(project_dir, project_root)
    project_dir = _contained_path(
        project_dir,
        project_root,
        label="Project directory",
    )
    if not project_dir.is_dir():
        raise ProjectPublicationReadError("Project directory is missing")

    for alternative in _json_alternatives(project_dir / "project.json"):
        record(alternative, project_dir)
    project_record_path = project_dir / "project.json"
    _contained_path(project_record_path, project_dir, label="Project record")
    project_payload = _read_json_object(
        project_record_path,
        label="Project record",
        parent=project_dir,
    )
    if project_payload.get("schema_version") != PROJECT_SCHEMA_VERSION:
        raise ProjectPublicationReadError("Unsupported project schema")
    project_id = _normalize_project_id(project_payload.get("project_id"))
    if expected_project_id is not None and project_id != expected_project_id:
        raise ProjectPublicationReadError(
            "Project record ID does not match its directory"
        )
    if bool(project_payload.get("trashed", False)):
        raise ProjectPublicationReadError("Project is trashed")
    project_name = _required_text(
        project_payload.get("name"),
        label="Project name",
    )
    _required_text(project_payload.get("created_at"), label="Project created_at")
    _required_text(project_payload.get("updated_at"), label="Project updated_at")
    execution_lock = project_payload.get("execution_lock")
    if execution_lock is not None and not isinstance(execution_lock, Mapping):
        raise ProjectPublicationReadError(
            "Project execution_lock must be an object or null"
        )
    if execution_lock is not None:
        _json_copy(dict(execution_lock), label="Project execution lock")

    record(project_dir / f"{NETWORK_SUBSYSTEM}_{project_id}", project_dir)
    builder_dir = _contained_path(
        project_dir / f"{NETWORK_SUBSYSTEM}_{project_id}",
        project_dir,
        label="Network builder directory",
    )
    for alternative in _json_alternatives(builder_dir / "publication.json"):
        record(alternative, builder_dir)
    publication_path = builder_dir / "publication.json"
    _contained_path(publication_path, builder_dir, label="Network publication")
    if not publication_path.is_file():
        raise ProjectPublicationReadError("No Network publication is available")
    publication_payload = _read_json_object(
        publication_path,
        label="Network publication",
        parent=builder_dir,
    )
    normalized = _validate_publication(publication_payload, project_id=project_id)
    if UNIFIED_NETWORK_ARTIFACT_KEY not in normalized["artifacts"]:
        raise ProjectPublicationReadError("Network publication has no 'unified_network' artifact")
    unified_reference = normalized["artifacts"][UNIFIED_NETWORK_ARTIFACT_KEY]
    return _NetworkPublicationMetadata(
        publication=NetworkPublication(
            project_id=project_id, project_name=project_name,
            revision=normalized["revision"], published_at=normalized["published_at"],
            publication_fingerprint=normalized["publication_fingerprint"],
            artifact_sha256=unified_reference["sha256"],
            artifact_path=builder_dir / unified_reference["path"],  # lexical, never dereferenced
            summary=dict(normalized["summary"]),
        ),
        builder_dir=builder_dir, manifest=normalized,
    )


def _validate_network_publication_directory(
    project_root: Path,
    project_dir: Path,
    *,
    expected_project_id: str | None,
    dependencies: _DependencyRecorder | None = None,
    metadata_dependencies: _DependencyRecorder | None = None,
    expected_revision: int | None = None,
    expected_fingerprint: str | None = None,
) -> tuple[NetworkPublication, dict[str, Any]]:
    """Read shared metadata, then strictly check every referenced output."""
    prefix_dependencies = dependencies or _DependencyRecorder()
    metadata = _read_network_publication_metadata(
        project_root, project_dir, expected_project_id=expected_project_id,
        dependencies=prefix_dependencies,
    )
    if metadata_dependencies is not None:
        metadata_dependencies.signatures.update(prefix_dependencies.signatures)
        metadata_dependencies._unreadable = prefix_dependencies._unreadable
    publication = metadata.publication
    if (
        (expected_revision is not None and (
            type(expected_revision) is not int or publication.revision != expected_revision
        ))
        or (expected_fingerprint is not None and publication.publication_fingerprint != expected_fingerprint)
    ):
        raise ProjectPublicationReadError("Selected publication changed. Refresh and select again.")
    if not prefix_dependencies.stable():
        raise ProjectPublicationReadError("Publication metadata changed while being read. Refresh and try again.")
    record = dependencies.record if dependencies is not None else _ignore_dependency
    builder_dir, normalized = metadata.builder_dir, metadata.manifest

    validated_artifacts: dict[str, Path] = {}
    validated_json_payloads: dict[str, Any] = {}
    for artifact_key, reference in normalized["artifacts"].items():
        is_json = reference["path"].endswith((".json", ".json.gz"))
        for alternative in (
            _json_alternatives(builder_dir / reference["path"])
            if is_json
            else (builder_dir / reference["path"],)
        ):
            record(alternative, builder_dir)
        logical_path = _contained_path(
            builder_dir / reference["path"],
            builder_dir,
            label=f"Publication artifact {artifact_key!r}",
        )
        if is_json:
            try:
                artifact_path = resolve_json_path(logical_path)
                artifact_path = _contained_path(
                    artifact_path,
                    builder_dir,
                    label=f"Publication artifact {artifact_key!r}",
                )
                payload = load_json(
                    logical_path,
                    expected_sha256=reference["sha256"],
                )
            except (JsonIOError, OSError, TypeError, ValueError) as exc:
                raise ProjectPublicationReadError(
                    f"Publication artifact is invalid: {artifact_key}: {exc}"
                ) from exc
            validated_json_payloads[artifact_key] = payload
        else:
            artifact_path = logical_path
        if not artifact_path.is_file():
            raise ProjectPublicationReadError(
                f"Publication artifact is missing: {artifact_key}"
            )
        if not is_json and _sha256_path(artifact_path) != reference["sha256"]:
            raise ProjectPublicationReadError(
                f"Publication artifact checksum mismatch: {artifact_key}"
            )
        validated_artifacts[artifact_key] = artifact_path

    if UNIFIED_NETWORK_ARTIFACT_KEY not in validated_artifacts:
        raise ProjectPublicationReadError(
            "Network publication has no 'unified_network' artifact"
        )
    unified_path = validated_artifacts[UNIFIED_NETWORK_ARTIFACT_KEY]
    unified_payload = validated_json_payloads.get(UNIFIED_NETWORK_ARTIFACT_KEY)
    if not isinstance(unified_payload, dict):
        raise ProjectPublicationReadError(
            "Unified network artifact must contain a JSON object"
        )
    meta = unified_payload.get("meta")
    if not isinstance(meta, Mapping) or meta.get("kind") != "unified_network":
        raise ProjectPublicationReadError(
            "Unified network artifact must declare meta.kind 'unified_network'"
        )

    publication = replace(publication, artifact_path=unified_path)
    return publication, unified_payload


class _DependencyRecorder:
    """File signatures for every path one publication validation touches."""

    def __init__(self) -> None:
        self.signatures: dict[tuple[str, str], tuple[Any, ...]] = {}
        self._unreadable = False

    def record(self, path: Path, parent: Path) -> None:
        key = (str(path), str(parent))
        if key in self.signatures:
            return
        try:
            self.signatures[key] = _dependency_signature(path, parent)
        except OSError:
            self._unreadable = True

    def stable(self) -> bool:
        """True when every dependency was readable and is still unchanged."""

        return not self._unreadable and _dependencies_unchanged(self.signatures)


def _ignore_dependency(path: Path, parent: Path) -> None:
    return None


def _json_alternatives(path: Path) -> tuple[Path, Path]:
    """Plain and gzip siblings, as ``resolve_json_path`` considers them."""

    if path.name.endswith(".json.gz"):
        return path.with_name(path.name[:-3]), path
    return path, path.with_name(path.name + ".gz")


def _dependency_signature(path: Path, parent: Path) -> tuple[Any, ...]:
    """Resolved identity and metadata; containment is part of the signature.

    Raises ``OSError`` when the path cannot be resolved or inspected, which
    callers treat as "not known to be current" rather than as a signature.
    """

    try:
        resolved_parent = parent.resolve()
        resolved = path.resolve()
    except RuntimeError as exc:  # symlink loops before Python 3.13
        raise OSError(str(exc)) from exc
    try:
        resolved.relative_to(resolved_parent)
    except ValueError:
        return ("outside", str(resolved))
    try:
        status = os.stat(resolved)
    except (FileNotFoundError, NotADirectoryError):
        return ("missing", str(resolved))
    kind = stat.S_IFMT(status.st_mode)
    if stat.S_ISDIR(status.st_mode):
        # Directory timestamps change with unrelated siblings; every file the
        # validation reads is signed individually, including absent ones.
        return (kind, str(resolved), status.st_dev, status.st_ino)
    return (
        kind,
        str(resolved),
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


def _cached_entry_reusable(entry: Any) -> bool:
    """Reject obsolete module instances and malformed disposable metadata."""
    if not isinstance(entry, dict) or not isinstance(
        entry.get("result"), (NetworkPublication, ProjectPublicationIssue)
    ):
        return False
    signatures = entry.get("dependencies")
    if not isinstance(signatures, dict) or not signatures:
        return False
    for key, signature in signatures.items():
        if (
            not isinstance(key, tuple) or len(key) != 2
            or not all(isinstance(part, str) for part in key)
            or not isinstance(signature, tuple) or not signature
        ):
            return False
    try:
        return _dependencies_unchanged(signatures)
    except (TypeError, ValueError, OSError):
        return False


def _unexpected_discovery_issue(project_dir: Path, result: Any) -> ProjectPublicationIssue:
    logger.error("Unexpected publication discovery result for %s: %s", project_dir.name, type(result).__name__)
    return ProjectPublicationIssue(
        project_id=_PROJECT_DIR.fullmatch(project_dir.name).group(1),
        project_label=f"Project {project_dir.name.removeprefix('project_')}",
        reason="Publication discovery returned an unexpected record. Refresh the project list to retry.",
    )


def _dependencies_unchanged(signatures: Mapping[tuple[str, str], tuple[Any, ...]]) -> bool:
    for (path, parent), signature in signatures.items():
        try:
            if _dependency_signature(Path(path), Path(parent)) != signature:
                return False
        except OSError:
            return False
    return True


def _is_transient_read_failure(exc: BaseException) -> bool:
    """True when an I/O error, not stable file content, caused the failure.

    Missing files are stable because their absence is signed; corrupt gzip
    streams surface as ``BadGzipFile`` (an ``OSError``) but are content.
    """

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and not isinstance(
            current,
            (FileNotFoundError, NotADirectoryError, IsADirectoryError, gzip.BadGzipFile),
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _validate_publication(
    payload: Mapping[str, Any],
    *,
    project_id: str,
) -> dict[str, Any]:
    if payload.get("schema_version") != PUBLICATION_SCHEMA_VERSION:
        raise ProjectPublicationReadError("Unsupported publication schema")
    normalized_project_id = _normalize_project_id(payload.get("project_id"))
    builder_id = _normalize_project_id(payload.get("builder_id"))
    if normalized_project_id != project_id:
        raise ProjectPublicationReadError("Publication project mismatch")
    if builder_id != project_id:
        raise ProjectPublicationReadError(
            "Publication builder_id must match project_id"
        )
    if payload.get("subsystem") != NETWORK_SUBSYSTEM:
        raise ProjectPublicationReadError(
            "Publication subsystem must be 'network_builder'"
        )
    revision = payload.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ProjectPublicationReadError("Publication revision must be positive")
    if payload.get("status") != "completed":
        raise ProjectPublicationReadError(
            "Only completed publications are available"
        )
    published_at = _required_text(
        payload.get("published_at"),
        label="Publication time",
    )

    source = payload.get("source")
    if source is not None and not isinstance(source, Mapping):
        raise ProjectPublicationReadError(
            "Publication source must be an object or null"
        )
    normalized_source = (
        _json_copy(dict(source), label="Publication source")
        if source is not None
        else None
    )

    raw_artifacts = payload.get("artifacts")
    if not isinstance(raw_artifacts, Mapping) or not raw_artifacts:
        raise ProjectPublicationReadError("Publication requires artifacts")
    artifacts: dict[str, dict[str, str]] = {}
    for raw_key, raw_reference in raw_artifacts.items():
        key = str(raw_key or "").strip()
        if not _SAFE_KEY.fullmatch(key):
            raise ProjectPublicationReadError(
                f"Unsafe publication artifact key: {raw_key!r}"
            )
        if not isinstance(raw_reference, Mapping):
            raise ProjectPublicationReadError(
                f"Publication artifact {key!r} must be an object"
            )
        checksum = str(raw_reference.get("sha256") or "").lower()
        if not _SHA256.fullmatch(checksum):
            raise ProjectPublicationReadError(
                f"Publication artifact {key!r} has an invalid checksum"
            )
        artifacts[key] = {
            "path": _relative_artifact_path(raw_reference.get("path")),
            "sha256": checksum,
            "artifact_type": _required_text(
                raw_reference.get("artifact_type"),
                label=f"Publication artifact {key!r} type",
            ),
        }

    raw_summary = payload.get("summary", {})
    if not isinstance(raw_summary, Mapping):
        raise ProjectPublicationReadError(
            "Publication summary must be an object"
        )
    summary = _json_copy(dict(raw_summary), label="Publication summary")
    fingerprint = str(payload.get("publication_fingerprint") or "").lower()
    if not _SHA256.fullmatch(fingerprint):
        raise ProjectPublicationReadError("Invalid publication fingerprint")

    canonical_body = {
        "schema_version": PUBLICATION_SCHEMA_VERSION,
        "project_id": project_id,
        "builder_id": builder_id,
        "subsystem": NETWORK_SUBSYSTEM,
        "revision": revision,
        "status": "completed",
        "published_at": published_at,
        "source": normalized_source,
        "artifacts": artifacts,
        "summary": summary,
    }
    if _fingerprint(canonical_body) != fingerprint:
        raise ProjectPublicationReadError("Publication fingerprint mismatch")
    return {
        **canonical_body,
        "publication_fingerprint": fingerprint,
    }


def _read_json_object(
    path: Path, *, label: str, parent: Path | None = None
) -> dict[str, Any]:
    try:
        if parent is not None:
            # Validate the selected plain/gzip representation before opening
            # it; containment of a missing logical .json alone is insufficient.
            physical = resolve_json_path(path)
            _contained_path(physical, parent, label=label)
            # Retain the logical representation for JSON conflict resolution;
            # resolving a contained symlink target would introduce a second,
            # unsigned set of target-stem JSON alternatives.
            path = physical
        payload = load_json(path, expected_type=dict)
    except (JsonIOError, OSError, TypeError, ValueError) as exc:
        raise ProjectPublicationReadError(f"{label} is invalid: {exc}") from exc
    return payload


def _normalize_project_id(value: Any) -> str:
    text = str(value or "").strip()
    if not text.isdigit() or int(text) < 1:
        raise ProjectPublicationReadError(
            "Project ID must be a positive integer"
        )
    return str(int(text))


def _required_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise ProjectPublicationReadError(f"{label} must be a string")
    text = " ".join(value.split())
    if not text:
        raise ProjectPublicationReadError(f"{label} must be non-empty")
    return text


def _relative_artifact_path(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    path = PurePosixPath(text)
    if (
        not text
        or "\x00" in text
        or not path.parts
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ProjectPublicationReadError(
            f"Unsafe publication artifact path: {value!r}"
        )
    return path.as_posix()


def _contained_path(path: Path, parent: Path, *, label: str) -> Path:
    try:
        resolved_parent = parent.resolve()
        resolved_path = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ProjectPublicationReadError(
            f"{label} cannot be resolved: {exc}"
        ) from exc
    try:
        resolved_path.relative_to(resolved_parent)
    except ValueError as exc:
        raise ProjectPublicationReadError(
            f"{label} resolves outside its allowed directory"
        ) from exc
    return resolved_path


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ProjectPublicationReadError(
            f"{label} must be JSON-compatible and must not contain NaN"
        ) from exc


def _fingerprint(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(262_144), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ProjectPublicationReadError(
            f"Publication artifact cannot be read: {path.name}: {exc}"
        ) from exc
    return digest.hexdigest()


__all__ = [
    "LoadedNetworkPublication",
    "NetworkPublication",
    "NetworkPublicationCatalog",
    "PROJECT_ROOT_ENV",
    "ProjectPublicationIssue",
    "ProjectPublicationReadError",
    "discover_network_publications",
    "discover_network_publications_cached",
    "load_network_publication",
    "resolve_project_root",
]
