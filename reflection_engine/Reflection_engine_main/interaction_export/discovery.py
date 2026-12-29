"""Read-only, bounded companion trace discovery and strict manifest path validation.

Shared by preview and execution. Never scans home directories, neighbouring runs
or live continuation stores, and never auto-attaches on a path or run ID alone.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import threading
from typing import Any

from .contracts import (
    CompanionSpec,
    CompanionValidationError,
    DiscoveryCandidate,
    DiscoveryOutcome,
    DiscoveryResult,
    SelectionMode,
    SourceStabilityError,
    sanitize_detail,
)

_HASH_CHUNK = 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_SHA_CACHE_MAX = 16
_SHA_LOCK = threading.Lock()
_SHA_CACHE: OrderedDict[tuple[str, int, int, int, int], tuple[str, int]] = OrderedDict()

_REFUSED_CSV_SUFFIXES = (".withheld.csv", ".corrupt.csv")


def clear_companion_caches() -> None:
    """Clear bounded process-local file hash cache (for explicit reloads and tests)."""
    with _SHA_LOCK:
        _SHA_CACHE.clear()


def file_stat_token(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def cached_file_sha256(
    path: Path,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[str, int]:
    """Compute streaming SHA-256 cached by exact (path, dev, ino, size, mtime_ns)."""
    before = file_stat_token(path)
    cache_key = (str(path), *before)
    with _SHA_LOCK:
        if cache_key in _SHA_CACHE:
            _SHA_CACHE.move_to_end(cache_key)
            return _SHA_CACHE[cache_key]

    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            if cancel_check is not None:
                cancel_check()
            digest.update(chunk)
            size += len(chunk)
    after = file_stat_token(path)
    if before != after:
        raise SourceStabilityError("Companion file changed while verifying its content hash.")
    result = (digest.hexdigest(), size)
    with _SHA_LOCK:
        _SHA_CACHE[cache_key] = result
        if len(_SHA_CACHE) > _SHA_CACHE_MAX:
            _SHA_CACHE.popitem(last=False)
    return result


def _is_safe_single_component(name: str) -> bool:
    if not name or "\x00" in name or "/" in name or "\\" in name:
        return False
    if name in {".", ".."} or ":" in name:
        return False
    return True


def _reject_symlink_chain(root: Path, relative_parts: Sequence[str]) -> Path:
    """Walk every path segment from root without following any symlink."""
    if root.is_symlink():
        raise CompanionValidationError("Artifact root may not be a symbolic link.")
    current = root
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            raise CompanionValidationError("Artifact path traverses a symbolic link and is refused.")
    return current


def validate_safe_member_path(stage_root: Path, rel_path: str) -> Path:
    """Validate a manifest-relative path against traversal, absolute escape, symlinks and non-regular files."""
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
        raise CompanionValidationError("Manifest contains an empty or malformed file path.")
    if "\\" in rel_path or rel_path.startswith("/") or (len(rel_path) >= 2 and rel_path[1] == ":"):
        raise CompanionValidationError("Manifest file path must be relative to its artifact root.")
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
        raise CompanionValidationError("Manifest file path contains forbidden traversal segments.")
    target = _reject_symlink_chain(stage_root, posix.parts)
    if not target.exists():
        raise CompanionValidationError(
            f"Manifest target '{posix.name}' is missing from its artifact root."
        )
    resolved_root = stage_root.resolve(strict=True)
    resolved_target = target.resolve(strict=True)
    if not resolved_target.is_relative_to(resolved_root):
        raise CompanionValidationError("Manifest target escapes its permitted artifact root.")
    st = os.lstat(target)
    if not stat.S_ISREG(st.st_mode):
        raise CompanionValidationError("Manifest target must be a regular file.")
    return resolved_target


def validate_manual_regular_file(path: Path, *, label: str) -> Path:
    """Validate a directly selected regular file (manual CSV or manifest)."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise CompanionValidationError(f"Selected {label} path is invalid.")
    expanded = path.expanduser()
    if not expanded.exists():
        raise CompanionValidationError(f"Selected {label} does not exist.")
    if expanded.is_symlink():
        raise CompanionValidationError(f"Selected {label} may not be a symbolic link.")
    st = os.lstat(expanded)
    if not stat.S_ISREG(st.st_mode):
        raise CompanionValidationError(f"Selected {label} must be a regular file.")
    return expanded.resolve(strict=True)


def validate_completion_manifest(
    manifest_path: Path,
    *,
    expected_run_id: str,
    sealed_raw_sha256: str | None = None,
    sealed_source_size: int | None = None,
    expected_project_id: str | None = None,
    expected_attempt_id: str | None = None,
    verify_csv_hash: bool = True,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Validate simulation_completion.v1 strictly against sim/simulation_engine/headless/output_store.py."""
    if not _is_safe_single_component(expected_run_id):
        raise CompanionValidationError("Simulation run ID contains unsafe path characters.")
    resolved_manifest = validate_manual_regular_file(manifest_path, label="completion manifest")
    if resolved_manifest.stat().st_size > _MAX_MANIFEST_BYTES:
        raise CompanionValidationError("Completion manifest exceeds the bounded size limit.")
    try:
        doc = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CompanionValidationError("Completion manifest is not valid JSON.") from exc
    if not isinstance(doc, Mapping):
        raise CompanionValidationError("Completion manifest must be a JSON object.")
    if doc.get("schema_version") != "simulation_completion.v1":
        raise CompanionValidationError("Unsupported completion manifest schema_version.")
    if doc.get("run_id") != expected_run_id:
        raise CompanionValidationError("Completion manifest run_id does not match the simulation run ID.")

    attempt_id = doc.get("attempt_id")
    project_id = doc.get("project_id")
    input_fp = doc.get("input_fingerprint")
    report_fp = doc.get("report_fingerprint")
    for field_name, val in (
        ("attempt_id", attempt_id),
        ("project_id", project_id),
        ("input_fingerprint", input_fp),
        ("report_fingerprint", report_fp),
    ):
        if not isinstance(val, str) or not val.strip():
            raise CompanionValidationError(f"Completion manifest is missing required {field_name}.")

    if expected_project_id is not None and project_id != expected_project_id:
        raise CompanionValidationError("Completion manifest project_id disagrees with its directory.")
    if expected_attempt_id is not None and attempt_id != expected_attempt_id:
        raise CompanionValidationError("Completion manifest attempt_id disagrees with its directory.")

    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise CompanionValidationError("Completion manifest lacks a valid files inventory.")

    seen_paths: set[str] = set()
    entries_by_path: dict[str, Mapping[str, Any]] = {}
    for entry in files:
        if not isinstance(entry, Mapping):
            raise CompanionValidationError("Completion manifest contains a malformed file entry.")
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel or "\x00" in rel:
            raise CompanionValidationError("Completion manifest contains an invalid file path.")
        if "\\" in rel or rel.startswith("/") or (len(rel) >= 2 and rel[1] == ":"):
            raise CompanionValidationError("Completion manifest contains an absolute or backslash path.")
        posix = PurePosixPath(rel)
        if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
            raise CompanionValidationError("Completion manifest contains a traversal path.")
        normalized_rel = posix.as_posix()
        if normalized_rel in seen_paths:
            raise CompanionValidationError(
                f"Completion manifest contains duplicate inventory entry '{normalized_rel}'."
            )
        seen_paths.add(normalized_rel)
        size_val = entry.get("size")
        sha_val = entry.get("sha256")
        if isinstance(size_val, bool) or not isinstance(size_val, int) or size_val < 0:
            raise CompanionValidationError("Completion manifest entry has an invalid byte size.")
        if not isinstance(sha_val, str) or len(sha_val) != 64:
            raise CompanionValidationError("Completion manifest entry has an invalid SHA-256 digest.")
        entries_by_path[normalized_rel] = entry

    # Check whether the manifest's reflection source inventory cryptographically binds to the sealed import.
    source_bound = False
    binding_path: str | None = None
    if sealed_raw_sha256 and sealed_source_size is not None:
        candidate_signal_paths = (
            f"canonical/reflection_signals_simulation_engine_{expected_run_id}.json",
            "raw/reflection_signals_capture.json",
        )
        for sig_path in candidate_signal_paths:
            sig_entry = entries_by_path.get(sig_path)
            if (
                sig_entry is not None
                and sig_entry["sha256"] == sealed_raw_sha256
                and sig_entry["size"] == sealed_source_size
            ):
                source_bound = True
                binding_path = sig_path
                break

    csv_entry = entries_by_path.get("raw/generator_behaviour.csv")
    if csv_entry is None:
        return {
            "doc": doc,
            "attempt_id": attempt_id,
            "project_id": project_id,
            "source_bound": source_bound,
            "binding_path": binding_path,
            "csv_path": None,
            "csv_sha256": None,
            "csv_size": None,
            "csv_stat": None,
            "manifest_stat": file_stat_token(resolved_manifest),
        }

    # Resolve stage root strictly under this attempt directory (no symlinked ancestors!).
    attempt_root = resolved_manifest.parent
    stage_candidates = (
        ("output", "runtime_data", expected_run_id, "simulation_engine_output"),
        (),
    )
    resolved_csv: Path | None = None
    for rel_parts in stage_candidates:
        stage_dir = _reject_symlink_chain(attempt_root, rel_parts)
        if stage_dir.is_dir():
            cand_csv = stage_dir / "raw" / "generator_behaviour.csv"
            if cand_csv.exists() or cand_csv.is_symlink():
                resolved_csv = validate_safe_member_path(stage_dir, "raw/generator_behaviour.csv")
                break
    if resolved_csv is None:
        raise CompanionValidationError(
            "generator_behaviour.csv listed in completion manifest is missing from the attempt stage."
        )

    csv_stat = file_stat_token(resolved_csv)
    actual_size = csv_stat[2]
    if actual_size != csv_entry["size"]:
        raise CompanionValidationError(
            f"Companion CSV size ({actual_size}) does not match completion manifest ({csv_entry['size']})."
        )
    actual_sha = csv_entry["sha256"]
    if verify_csv_hash:
        actual_sha, hashed_size = cached_file_sha256(resolved_csv, cancel_check=cancel_check)
        if hashed_size != csv_entry["size"] or actual_sha != csv_entry["sha256"]:
            raise CompanionValidationError("Companion CSV SHA-256 does not match completion manifest.")

    return {
        "doc": doc,
        "attempt_id": attempt_id,
        "project_id": project_id,
        "source_bound": source_bound,
        "binding_path": binding_path,
        "csv_path": resolved_csv,
        "csv_sha256": actual_sha,
        "csv_size": actual_size,
        "csv_stat": csv_stat,
        "manifest_stat": file_stat_token(resolved_manifest),
    }


def default_trusted_roots(repo_root: Path | None = None) -> tuple[Path, ...]:
    root = repo_root or Path(__file__).resolve().parents[3]
    return (
        root / "sim" / "runtime_data",
        root / "runtime_data",
    )


def _sealed_binding_from_record(record: Any) -> tuple[str, str | None, int | None, bool]:
    """Extract (simulation_run_id, sealed_raw_sha256, sealed_source_size, is_scoped) without reading full source."""
    from reflection_engine.Reflection_engine_main.dataset_reporting import IndexedReportRecord
    from reflection_engine.Reflection_engine_main.imported_dataset import (
        SCHEMA as IMPORT_SCHEMA,
        ImportedDatasetRef,
    )
    from reflection_engine.Reflection_engine_main.comparability_ingestion import (
        extract_reflection_payload,
    )

    is_indexed_report = isinstance(record, IndexedReportRecord)
    if is_indexed_report:
        uploaded = record.source_record.uploaded_json
        measurement = record.source_record.measurement
    elif isinstance(record, ImportedDatasetRef):
        uploaded, measurement = record, None
    elif isinstance(record, Mapping):
        if record.get("schema_version") == IMPORT_SCHEMA:
            uploaded, measurement = record, None
        elif "uploaded_json" in record:
            uploaded, measurement = record["uploaded_json"], record.get("measurement")
        else:
            uploaded, measurement = record, None
    else:
        uploaded = getattr(record, "uploaded_json", None)
        measurement = getattr(record, "measurement", None)

    if isinstance(uploaded, ImportedDatasetRef):
        return uploaded.run_id, uploaded.raw_sha256, uploaded.source_size, False
    if isinstance(uploaded, Mapping) and uploaded.get("schema_version") == IMPORT_SCHEMA:
        return (
            str(uploaded["run_id"]),
            str(uploaded.get("raw_sha256") or "") or None,
            int(uploaded["source_size"]) if uploaded.get("source_size") is not None else None,
            False,
        )
    if isinstance(uploaded, Mapping):
        payload, _ = extract_reflection_payload(dict(uploaded))
        run_id = str(payload.get("run_id") or "")
        is_scoped = bool(
            "_report_known_agent_ids" in uploaded
            or (
                isinstance(measurement, Mapping)
                and bool(measurement.get("parent_dataset_sha256"))
                and not is_indexed_report
            )
        )
        return run_id, None, None, is_scoped
    raise CompanionValidationError("Record does not expose a sealed simulation run binding.")


def discover_companion(
    record: Any,
    *,
    mode: SelectionMode | str = SelectionMode.AUTO,
    manual_path: Path | str | None = None,
    trusted_roots: Sequence[Path | str] | None = None,
    verify_hashes: bool = True,
    cancel_check: Callable[[], None] | None = None,
) -> DiscoveryResult:
    """Resolve Auto, Manual or Sealed-only companion selection strictly without crawling."""
    sel_mode = mode if isinstance(mode, SelectionMode) else SelectionMode(str(mode))

    if sel_mode == SelectionMode.SEALED_ONLY:
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.NONE,
            selected_spec=None,
            selected_basename=None,
            match_basis="sealed_import_only",
            reason="Sealed import only selected; local simulation directories are not consulted.",
            candidates=(),
            can_export=True,
        )

    run_id, sealed_sha, sealed_size, is_scoped = _sealed_binding_from_record(record)
    if not run_id:
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.REFUSED,
            selected_spec=None,
            selected_basename=None,
            match_basis="missing_run_id",
            reason="Simulation run ID is missing from the sealed source.",
            can_export=False,
            error="Simulation run ID is missing from the sealed source.",
        )

    if sel_mode == SelectionMode.MANUAL:
        raw_text = str(manual_path or "").strip()
        if len(raw_text) >= 2 and raw_text[0] == raw_text[-1] and raw_text[0] in {'"', "'"}:
            raw_text = raw_text[1:-1].strip()
        if not raw_text:
            return DiscoveryResult(
                mode=sel_mode,
                outcome=DiscoveryOutcome.NEEDS_REVIEW,
                selected_spec=None,
                selected_basename=None,
                match_basis="manual_not_selected",
                reason="Enter a generator_behaviour.csv or completion.json manifest path, or switch to Sealed import only.",
                can_export=False,
            )
        if is_scoped:
            err = "Companion generator trace is disabled for scoped exports until the full run source is available."
            return DiscoveryResult(
                mode=sel_mode,
                outcome=DiscoveryOutcome.REFUSED,
                selected_spec=None,
                selected_basename=Path(raw_text).name,
                match_basis="scoped_refused",
                reason=err,
                can_export=False,
                error=err,
            )
        chosen = Path(raw_text)
        try:
            if chosen.suffix.lower() == ".json":
                resolved_manifest = validate_manual_regular_file(chosen, label="companion manifest")
                manifest_stat = file_stat_token(resolved_manifest)
                spec = CompanionSpec(
                    manifest_path=str(resolved_manifest),
                    manifest_stat=manifest_stat,
                    selection_mode=SelectionMode.MANUAL.value,
                    match_basis="manual_manifest",
                )
                return DiscoveryResult(
                    mode=sel_mode,
                    outcome=DiscoveryOutcome.VERIFIED,
                    selected_spec=spec,
                    selected_basename=resolved_manifest.name,
                    match_basis="manual_manifest",
                    reason="Manually selected manifest will be validated against the simulation run ID.",
                    can_export=True,
                )
            resolved_csv = validate_manual_regular_file(chosen, label="generator_behaviour.csv")
            lower_name = resolved_csv.name.lower()
            for bad in _REFUSED_CSV_SUFFIXES:
                if lower_name.endswith(bad):
                    raise CompanionValidationError(
                        f"Companion trace file {resolved_csv.name!r} is marked {bad.strip('.csv.')} and refused."
                    )
            csv_stat = file_stat_token(resolved_csv)
            spec = CompanionSpec(
                csv_path=str(resolved_csv),
                expected_size=csv_stat[2],
                expected_stat=csv_stat,
                selection_mode=SelectionMode.MANUAL.value,
                match_basis="manual_csv",
            )
            return DiscoveryResult(
                mode=sel_mode,
                outcome=DiscoveryOutcome.VERIFIED,
                selected_spec=spec,
                selected_basename=resolved_csv.name,
                match_basis="manual_csv",
                reason="Manually selected generator_behaviour.csv will be checked for run binding and coverage.",
                can_export=True,
            )
        except CompanionValidationError as exc:
            msg = sanitize_detail(str(exc)) or "Selected companion path was refused."
            return DiscoveryResult(
                mode=sel_mode,
                outcome=DiscoveryOutcome.REFUSED,
                selected_spec=None,
                selected_basename=chosen.name or None,
                match_basis="manual_refused",
                reason=msg,
                can_export=False,
                error=msg,
            )

    # SelectionMode.AUTO
    if is_scoped:
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.NONE,
            selected_spec=None,
            selected_basename=None,
            match_basis="scoped_disabled",
            reason="Auto companion discovery is disabled for scoped exports; exporting sealed scoped data only.",
            can_export=True,
        )
    if not _is_safe_single_component(run_id):
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.REFUSED,
            selected_spec=None,
            selected_basename=None,
            match_basis="unsafe_run_id",
            reason="Simulation run ID contains unsafe characters for path probing.",
            can_export=False,
            error="Simulation run ID contains unsafe characters for path probing.",
        )

    roots = tuple(Path(r) for r in (trusted_roots if trusted_roots is not None else default_trusted_roots()))
    verified_candidates: list[DiscoveryCandidate] = []
    verified_specs: list[CompanionSpec] = []
    unverified_candidates: list[DiscoveryCandidate] = []
    refused_reasons: list[str] = []
    seen_csv_paths: set[Path] = set()

    for root in roots:
        if cancel_check is not None:
            cancel_check()
        if not root.exists() or root.is_symlink() or not root.is_dir():
            continue

        # 1. Exact declared headless completion manifests: <root>/simulation_headless/<proj>/runtime/runs/<attempt>/completion.json
        headless_dir = root / "simulation_headless"
        if headless_dir.exists() and not headless_dir.is_symlink() and headless_dir.is_dir():
            try:
                project_dirs = sorted(headless_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                project_dirs = []
            for proj_dir in project_dirs:
                if proj_dir.is_symlink() or not proj_dir.is_dir():
                    continue
                runs_dir = proj_dir / "runtime" / "runs"
                if (
                    (proj_dir / "runtime").is_symlink()
                    or runs_dir.is_symlink()
                    or not runs_dir.is_dir()
                ):
                    continue
                try:
                    attempt_dirs = sorted(runs_dir.iterdir(), key=lambda p: p.name)
                except OSError:
                    attempt_dirs = []
                for attempt_dir in attempt_dirs:
                    if attempt_dir.is_symlink() or not attempt_dir.is_dir():
                        continue
                    manifest_file = attempt_dir / "completion.json"
                    if not manifest_file.exists() or manifest_file.is_symlink() or not manifest_file.is_file():
                        continue
                    # Fast bounded run_id pre-filter: never open outputs of other runs!
                    try:
                        if manifest_file.stat().st_size > _MAX_MANIFEST_BYTES:
                            continue
                        raw_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if not isinstance(raw_doc, Mapping) or raw_doc.get("run_id") != run_id:
                        continue
                    try:
                        validated = validate_completion_manifest(
                            manifest_file,
                            expected_run_id=run_id,
                            sealed_raw_sha256=sealed_sha,
                            sealed_source_size=sealed_size,
                            expected_project_id=proj_dir.name,
                            expected_attempt_id=attempt_dir.name,
                            verify_csv_hash=verify_hashes,
                            cancel_check=cancel_check,
                        )
                    except CompanionValidationError as exc:
                        refused_reasons.append(sanitize_detail(str(exc)) or "Manifest failed validation.")
                        continue

                    csv_resolved: Path | None = validated["csv_path"]
                    if csv_resolved is None:
                        continue
                    seen_csv_paths.add(csv_resolved)
                    if validated["source_bound"]:
                        cand = DiscoveryCandidate(
                            basename=csv_resolved.name,
                            path=str(csv_resolved),
                            manifest_path=str(manifest_file.resolve()),
                            attempt_id=validated["attempt_id"],
                            project_id=validated["project_id"],
                            verified=True,
                            match_basis="completion.json bound by sealed source SHA-256",
                            expected_sha256=validated["csv_sha256"],
                            expected_size=validated["csv_size"],
                            reason=f"Verified attempt {validated['attempt_id']} matching sealed source SHA-256.",
                        )
                        spec = CompanionSpec(
                            csv_path=str(csv_resolved),
                            manifest_path=str(manifest_file.resolve()),
                            expected_sha256=validated["csv_sha256"],
                            expected_size=validated["csv_size"],
                            expected_stat=validated["csv_stat"],
                            manifest_stat=validated["manifest_stat"],
                            lineage=validated["attempt_id"],
                            selection_mode=SelectionMode.AUTO.value,
                            match_basis=cand.match_basis,
                        )
                        verified_candidates.append(cand)
                        verified_specs.append(spec)
                    else:
                        unverified_candidates.append(
                            DiscoveryCandidate(
                                basename=csv_resolved.name,
                                path=str(csv_resolved),
                                manifest_path=str(manifest_file.resolve()),
                                attempt_id=validated["attempt_id"],
                                project_id=validated["project_id"],
                                verified=False,
                                match_basis="completion_manifest_unbound",
                                expected_sha256=validated["csv_sha256"],
                                expected_size=validated["csv_size"],
                                reason=(
                                    "Found completion.json for this run_id, but the sealed import lacks a matching "
                                    "source SHA-256 entry in its inventory."
                                ),
                            )
                        )

        # 2. Exact compatibility path for THIS run_id only (never auto-attached without manifest binding).
        compat_parts = (run_id, "simulation_engine_output", "raw", "generator_behaviour.csv")
        try:
            compat_target = _reject_symlink_chain(root, compat_parts)
        except CompanionValidationError:
            continue
        if compat_target.exists():
            try:
                st = os.lstat(compat_target)
                if stat.S_ISREG(st.st_mode):
                    resolved_compat = compat_target.resolve(strict=True)
                    if resolved_compat not in seen_csv_paths:
                        unverified_candidates.append(
                            DiscoveryCandidate(
                                basename=resolved_compat.name,
                                path=str(resolved_compat),
                                verified=False,
                                match_basis="unverified_path_only",
                                expected_size=st.st_size,
                                reason=(
                                    "Found generator_behaviour.csv at the compatibility run path without a "
                                    "cryptographically bound completion.json manifest."
                                ),
                            )
                        )
            except OSError:
                continue

    if len(verified_candidates) == 1:
        chosen_cand = verified_candidates[0]
        chosen_spec = verified_specs[0]
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.VERIFIED,
            selected_spec=chosen_spec,
            selected_basename=chosen_cand.basename,
            match_basis=chosen_cand.match_basis,
            reason=chosen_cand.reason or "Uniquely verified completion.json match.",
            candidates=(chosen_cand,),
            can_export=True,
        )

    if len(verified_candidates) > 1:
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.AMBIGUOUS,
            selected_spec=None,
            selected_basename=None,
            match_basis="multiple_verified_attempts",
            reason=(
                f"Auto found {len(verified_candidates)} plausible verified attempts for this run. "
                "Select one explicitly in Manual mode or switch to Sealed import only."
            ),
            candidates=tuple(verified_candidates),
            can_export=False,
        )

    if unverified_candidates:
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.NEEDS_REVIEW,
            selected_spec=None,
            selected_basename=unverified_candidates[0].basename,
            match_basis="weak_binding_abstained",
            reason=(
                "Auto found a candidate generator_behaviour.csv for this run ID, but could not verify its origin "
                "against a cryptographically bound completion.json manifest. Review and choose Manual mode or switch to Sealed import only."
            ),
            candidates=tuple(unverified_candidates),
            can_export=False,
        )

    if refused_reasons:
        msg = refused_reasons[0]
        return DiscoveryResult(
            mode=sel_mode,
            outcome=DiscoveryOutcome.REFUSED,
            selected_spec=None,
            selected_basename=None,
            match_basis="candidate_refused",
            reason=f"A matching completion manifest failed verification: {msg}",
            can_export=False,
            error=msg,
        )

    return DiscoveryResult(
        mode=sel_mode,
        outcome=DiscoveryOutcome.NONE,
        selected_spec=None,
        selected_basename=None,
        match_basis="no_candidate_found",
        reason="No local generator_behaviour.csv or completion manifest was found for this run; exporting from the sealed import only.",
        candidates=(),
        can_export=True,
    )
