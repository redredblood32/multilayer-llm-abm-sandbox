"""Retained attempt results and journaled publication to the compatibility path.

Call publication/recovery only while holding the run's domain lock. Output files
belong to an attempt forever; publication copies them, never moves the originals.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from simulation_engine.contracts.contract import (
    simulation_engine_step_0_plan_path,
    simulation_engine_run_report_path,
)
from simulation_engine.shared.report_json import normalize_report_json, report_json_bytes
from .atomic_io import atomic_copy_file, atomic_write_json, json_fingerprint, read_json_object, sha256_path
from simulation_engine.shared.report_stream import scan_file
from .report_artifacts import read_evidence, receipt_path, write_evidence
from .atomic_io import _atomic_writer
from .run_store import SimulationRunStore
from .runner import _stage_dir, _stage_files, _assert_no_execution_failures


def artifact_root(store: SimulationRunStore) -> Path:
    root = store.run_dir / "output"
    if root.is_symlink():
        raise ValueError("Attempt output may not be a symbolic link")
    return root


def evidence_path(store: SimulationRunStore) -> Path:
    return _stage_dir(artifact_root(store), store.read_state().run_id) / "raw" / "computation_complete.json"


def completion_path(store: SimulationRunStore) -> Path:
    return store.run_dir / "completion.json"


def read_computation(store: SimulationRunStore) -> dict[str, Any]:
    state = store.read_state()
    payload = store.read_input(expected_fingerprint=state.input_fingerprint)
    if (any(payload.get(key) != getattr(state, key) for key in ("attempt_id", "project_id", "run_id"))
            or payload["step_0_plan"].get("run_config", {}).get("run_id") != state.run_id):
        raise ValueError("Completed computation input identity mismatch")
    stage = _stage_dir(artifact_root(store), state.run_id)
    _stage_files(stage)  # also rejects symlinks in intermediate directories
    evidence = read_evidence(stage, state.run_id, state.input_fingerprint)
    report = evidence["audit"].projection
    if not isinstance(report, dict) or report.get("run_id") != state.run_id or report.get("status") != "success":
        raise ValueError("No successful completed computation is available")
    plan_path = simulation_engine_step_0_plan_path(artifact_root(store), state.run_id)
    if json_fingerprint(read_json_object(plan_path)) != state.input_fingerprint:
        raise ValueError("Retained plan differs from frozen input")
    _assert_no_execution_failures(report)
    config = payload["step_0_plan"]["run_config"]
    dp_count = int(config.get("decision_points", 1))
    tick_count = int(config.get("ticks_per_decision_point", 1))
    if dp_count <= 0 or tick_count <= 0:
        raise ValueError("Frozen computation counts must be positive")
    configured_steps = config.get("execution_plan")
    expected_steps = None
    if configured_steps is not None:
        if not isinstance(configured_steps, list) or any(not isinstance(step, dict) for step in configured_steps):
            raise ValueError("Frozen execution plan is invalid")
        expected_steps = {
            str(step.get("step_id", f"step_{index}")).strip()
            for index, step in enumerate(configured_steps, start=1)
        }
    points = report.get("decision_points", {})
    total_ticks = report.get("run_summary", {}).get("total_ticks_run")
    if (set(points) != {str(dp) for dp in range(1, dp_count + 1)}
            or type(total_ticks) is not int or total_ticks != dp_count * tick_count):
        raise ValueError("Completed report does not cover the configured decision points")
    for point in points.values():
        if set(point.get("ticks", {})) != {str(tick) for tick in range(1, tick_count + 1)}:
            raise ValueError("Completed report does not cover the configured ticks")
        if expected_steps is not None:
            for tick in point["ticks"].values():
                if set(tick.get("steps", {})) != expected_steps:
                    raise ValueError("Completed report does not cover the configured execution steps")
    return evidence


def _inventory(stage: Path) -> list[dict[str, Any]]:
    return [{"path": path.relative_to(stage).as_posix(), "size": path.stat().st_size,
             "sha256": sha256_path(path)} for path in _stage_files(stage)]


def capture_completion(store: SimulationRunStore) -> dict[str, Any]:
    """Commit evidence even when a subsequent report copy failed to be written."""
    if completion_path(store).exists():
        return validate_completion(store)
    evidence = read_computation(store)
    state = store.read_state()
    manifest = {
        "schema_version": "simulation_completion.v1", "attempt_id": state.attempt_id,
        "project_id": state.project_id, "run_id": state.run_id,
        "input_fingerprint": state.input_fingerprint,
        "report_fingerprint": evidence["report_fingerprint"],
        "files": _inventory(_stage_dir(artifact_root(store), state.run_id)),
    }
    atomic_write_json(completion_path(store), manifest)
    return manifest


def validate_completion(store: SimulationRunStore) -> dict[str, Any]:
    manifest = read_json_object(completion_path(store))
    state = store.read_state()
    if (manifest.get("schema_version") != "simulation_completion.v1"
            or any(manifest.get(key) != getattr(state, key) for key in
                   ("attempt_id", "project_id", "run_id", "input_fingerprint"))):
        raise ValueError("Completion manifest identity mismatch")
    stage = _stage_dir(artifact_root(store), state.run_id)
    if manifest.get("files") != _inventory(stage):
        raise ValueError("Retained output fingerprint mismatch")
    evidence = read_computation(store)
    if manifest.get("report_fingerprint") != evidence["report_fingerprint"]:
        raise ValueError("Completed report fingerprint mismatch")
    return manifest


def recoverable(store: SimulationRunStore) -> bool:
    try:
        if completion_path(store).exists():
            validate_completion(store)
        else:
            # A full disk may have prevented the manifest write. The atomic
            # computation record already binds the report and input hashes.
            read_computation(store)
        return True
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def prepare_finalization(store: SimulationRunStore, source: SimulationRunStore) -> None:
    """Copy a proven computation; reconstruct only missing deterministic copies."""
    if source.run_dir.parent != store.run_dir.parent:
        raise ValueError("Finalization source must belong to this project's attempt store")
    original = capture_completion(source)
    state = store.read_state()
    if any(original.get(key) != getattr(state, key) for key in
           ("project_id", "run_id", "input_fingerprint")):
        raise ValueError("Finalization source does not match this attempt")
    source_stage = _stage_dir(artifact_root(source), state.run_id)
    target = _stage_dir(artifact_root(store), state.run_id)
    _stage_files(target)
    # A retry of this same operation must not silently replace modified data.
    if completion_path(store).exists():
        validate_completion(store)
        return
    for item in original["files"]:
        source_file = source_stage / item["path"]
        destination = target / item["path"]
        if destination.exists() and sha256_path(destination) != item["sha256"]:
            raise ValueError("Finalization destination already contains different output")
        atomic_copy_file(source_file, destination, scratch_dir=target.parent)
    source_receipt = receipt_path(source_stage)
    if source_receipt.exists():
        atomic_copy_file(source_receipt, receipt_path(target))
    read_computation(store)
    root = artifact_root(store)
    plan = store.read_input()["step_0_plan"]
    for path, body in (
        (target / "raw" / "step_0_plan.json", plan),
        (simulation_engine_step_0_plan_path(root, state.run_id), plan),
    ):
        if not path.exists():
            with _atomic_writer(path, scratch_dir=target.parent) as writer:
                writer.write(report_json_bytes(normalize_report_json(body)))
    for path in (target / "raw" / "run_report.json", simulation_engine_run_report_path(root, state.run_id)):
        if not path.exists():
            with _atomic_writer(path, scratch_dir=target.parent) as writer:
                scan_file(evidence_path(store), embedded=True, target=writer)
    capture_completion(store)


def _publication_paths(store: SimulationRunStore, repo_root: Path) -> tuple[Path, Path, Path]:
    state = store.read_state()
    target = _stage_dir(repo_root, state.run_id)
    # Paths derive from validated identities, never from journal text.
    if not state.attempt_id.replace("_", "").isalnum():
        raise ValueError("Unsafe publication attempt identity")
    prepared = target.parent / f".simulation-prepared-{state.attempt_id}"
    previous = target.parent / f".simulation-previous-{state.attempt_id}"
    for path in (prepared, previous):
        if path.is_symlink():
            raise ValueError("Publication path may not be a symbolic link")
    return target, prepared, previous


def publication_journal(store: SimulationRunStore) -> Path:
    return store.run_dir / "publication.json"


def _rename(source: Path, target: Path) -> None:
    os.replace(source, target)
    # Make directory entry changes durable alongside the publication journal.
    from .atomic_io import _fsync_directory
    _fsync_directory(target.parent)


def recover_publication(store: SimulationRunStore, repo_root: Path) -> bool:
    """Finish a provably prepared publication, or restore the previous directory."""
    path = publication_journal(store)
    if not path.exists():
        return False
    journal = read_json_object(path)
    state = store.read_state()
    if (journal.get("schema_version") != "simulation_publication.v1"
            or journal.get("attempt_id") != state.attempt_id
            or journal.get("input_fingerprint") != state.input_fingerprint):
        raise ValueError("Publication journal identity mismatch")
    target, prepared, previous = _publication_paths(store, repo_root)
    expected = journal.get("files")
    if not isinstance(expected, list):
        raise ValueError("Publication journal manifest missing")
    if journal.get("phase") == "committed":
        # A later attempt may legitimately have replaced the compatibility path.
        return True
    if target.is_dir() and _inventory(target) == expected:
        journal["phase"] = "committed"
        atomic_write_json(path, journal)
        return True
    if prepared.is_dir() and _inventory(prepared) == expected:
        if target.exists():
            if previous.exists():
                raise RuntimeError("Publication conflict: previous and current output both exist")
            _rename(target, previous)
        _rename(prepared, target)
        journal["phase"] = "committed"
        atomic_write_json(path, journal)
        return True
    if not target.exists() and previous.exists():
        _rename(previous, target)
    raise RuntimeError("Prepared publication is incomplete; retained attempt output is available")


def publish_output(store: SimulationRunStore, repo_root: Path, manifest: dict[str, Any]) -> None:
    validate_completion(store)
    if publication_journal(store).exists():
        recover_publication(store, repo_root)
        return
    state = store.read_state()
    source = _stage_dir(artifact_root(store), state.run_id)
    target, prepared, _previous = _publication_paths(store, repo_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish only validated artifacts. Invalid diagnostic files stay retained.
    excluded = set(manifest.get("unpublished_files", []))
    inventory = _inventory(source)
    if inventory != manifest["files"]:
        raise ValueError("Attempt output changed after verification")
    entries = [entry for entry in inventory if entry["path"] not in excluded]
    _stage_files(prepared)
    for item in entries:
        destination = prepared / item["path"]
        if destination.exists() and sha256_path(destination) != item["sha256"]:
            raise ValueError("Prepared output fingerprint mismatch")
        atomic_copy_file(source / item["path"], destination, scratch_dir=prepared.parent)
    if _inventory(prepared) != entries:
        raise ValueError("Prepared output does not match verified manifest")
    atomic_write_json(publication_journal(store), {
        "schema_version": "simulation_publication.v1", "attempt_id": state.attempt_id,
        "input_fingerprint": state.input_fingerprint, "phase": "prepared", "files": entries,
    })
    recover_publication(store, repo_root)


def restore_publication_gap(store: SimulationRunStore, repo_root: Path) -> None:
    """On an interrupted rename pair, immediately make the previous output visible."""
    if not publication_journal(store).exists():
        return
    target, _prepared, previous = _publication_paths(store, repo_root)
    if not target.exists() and previous.is_dir():
        _rename(previous, target)


def preserve_legacy_output(store: SimulationRunStore, repo_root: Path, run_id: str) -> None:
    """Save legacy partial/new files before rollback, including Reflection captures."""
    source = _stage_dir(repo_root, run_id)
    destination = store.recovery_dir / "interrupted_output"
    marker = store.recovery_dir / "interrupted_manifest.json"
    if marker.exists():
        return
    entries = _inventory(source)
    _stage_files(destination)
    for item in entries:
        atomic_copy_file(source / item["path"], destination / item["path"])
    atomic_write_json(marker, {"attempt_id": store.read_state().attempt_id, "files": entries})
    if store.read_state().phase not in {"verifying", "publishing"}:
        return
    # Older workers wrote directly into the public directory. A fully written
    # successful report can still be retained as a finalization source.
    from .runner import verify_success_output
    try:
        payload = store.read_input()
        verify_success_output(repo_root=repo_root, step_0_plan=payload["step_0_plan"],
                              separate_reflection=True)
        target = _stage_dir(artifact_root(store), run_id)
        for item in entries:
            atomic_copy_file(destination / item["path"], target / item["path"])
        with tempfile.TemporaryFile(dir=target.parent) as spool:
            audit, _ = scan_file(simulation_engine_run_report_path(artifact_root(store), run_id), target=spool)
            write_evidence(target, spool, audit, run_id, store.read_state().input_fingerprint,
                           writer_receipt=False)
        capture_completion(store)
    except (OSError, ValueError, TypeError, RuntimeError):
        # Diagnostic files still exist in interrupted_output, even when they
        # cannot establish a completed computation.
        return
