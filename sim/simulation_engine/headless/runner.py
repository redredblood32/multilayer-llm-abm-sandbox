"""Artifact-protected execution around the unchanged Simulation processor."""

from __future__ import annotations

import re
import shutil
from contextlib import ExitStack
from .legacy_reflection import reflection_view
from pathlib import Path
from typing import Any, Mapping

from filelock import FileLock
from simulation_engine.shared.report_stream import audit_value, differing_path, file_events, scan_file, value_events
from simulation_engine.shared.report_json import normalize_report_json

from simulation_engine.contracts.contract import (
    simulation_engine_reflection_signals_capture_path,
    simulation_engine_reflection_signals_path,
    simulation_engine_run_report_path,
    simulation_engine_stage_paths,
    simulation_engine_step_0_plan_path,
)
from simulation_engine.contracts.reflection_v2_contract import (
    check_reflection_capture_schema,
    check_reflection_signals_payload,
)
from .backup_cleanup import cleanup_completed
from .atomic_io import (
    atomic_copy_file,
    atomic_write_json,
    contained_path,
    read_json_object,
    sha256_path,
    json_fingerprint,
)
from .run_store import SimulationRunStore, utc_now_iso
from .progress import project_progress_phase


_SAFE_ID = re.compile(r"[A-Za-z0-9._-]+")
_SECRET_TEXT = re.compile(
    r"(?i)(authorization|api[-_ ]?key|password|secret|access[-_ ]?token)"
    r"\s*[:=]\s*(?:bearer\s+)?[^\s,;]+|\bsk-[A-Za-z0-9._-]+"
)


def safe_error(error: Any, *, limit: int = 500) -> str:
    text = " ".join(str(error or type(error).__name__).split())
    text = _SECRET_TEXT.sub(r"\1=[REDACTED]", text)
    return (text or type(error).__name__)[:limit]


def _validated_run_id(value: Any) -> str:
    run_id = str(value or "").strip()
    if not run_id or run_id in {".", ".."} or _SAFE_ID.fullmatch(run_id) is None:
        raise ValueError("Simulation run_id is unsafe")
    return run_id


def _stage_dir(repo_root: str | Path, run_id: str) -> Path:
    resolved_repo_root = Path(repo_root).resolve()
    runtime_data_root = resolved_repo_root / "runtime_data"
    stage_dir = simulation_engine_stage_paths(
        resolved_repo_root,
        _validated_run_id(run_id),
    ).stage_dir
    for candidate in (runtime_data_root, stage_dir.parent, stage_dir):
        if candidate.exists() and candidate.is_symlink():
            raise ValueError("Simulation output path may not contain symbolic links")
    contained_path(runtime_data_root, stage_dir)
    return stage_dir


def _stage_files(stage_dir: Path) -> list[Path]:
    if not stage_dir.exists():
        return []
    if stage_dir.is_symlink() or not stage_dir.is_dir():
        raise ValueError("Simulation output stage must be a real directory")
    files: list[Path] = []
    for path in sorted(stage_dir.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise ValueError("Simulation output stage may not contain symbolic links")
        if path.is_file():
            files.append(path)
    return files


def snapshot_pre_attempt_output(
    run_store: SimulationRunStore,
    *,
    repo_root: str | Path,
    run_id: str,
) -> dict[str, Any]:
    stage_dir = _stage_dir(repo_root, run_id)
    if run_store.recovery_manifest_path.exists():
        return read_json_object(run_store.recovery_manifest_path)
    if run_store.recovery_files_dir.exists():
        shutil.rmtree(run_store.recovery_files_dir)
    run_store.recovery_files_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for source in _stage_files(stage_dir):
        relative = source.relative_to(stage_dir)
        target = run_store.recovery_files_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        entries.append(
            {
                "path": relative.as_posix(),
                "size": source.stat().st_size,
                "sha256": sha256_path(source),
            }
        )
    manifest = {
        "schema_version": "simulation_pre_attempt_manifest.v1",
        "attempt_id": run_store.read_state().attempt_id,
        "run_id": _validated_run_id(run_id),
        "stage_existed": stage_dir.is_dir(),
        "created_at": utc_now_iso(),
        "entries": entries,
    }
    atomic_write_json(run_store.recovery_manifest_path, manifest)
    return manifest


def _validated_manifest(
    run_store: SimulationRunStore,
    *,
    run_id: str,
) -> dict[str, Any]:
    manifest = read_json_object(run_store.recovery_manifest_path)
    state = run_store.read_state()
    if (
        manifest.get("schema_version") != "simulation_pre_attempt_manifest.v1"
        or manifest.get("attempt_id") != state.attempt_id
        or manifest.get("run_id") != _validated_run_id(run_id)
        or not isinstance(manifest.get("entries"), list)
    ):
        raise RuntimeError("Simulation recovery manifest identity is invalid")
    seen: set[str] = set()
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            raise RuntimeError("Simulation recovery manifest entry is invalid")
        relative = str(entry.get("path") or "")
        path = Path(relative)
        if (
            not relative
            or path.is_absolute()
            or ".." in path.parts
            or relative in seen
        ):
            raise RuntimeError("Simulation recovery manifest path is invalid")
        seen.add(relative)
        backup = run_store.recovery_files_dir / path
        if (
            not backup.is_file()
            or backup.is_symlink()
            or backup.stat().st_size != int(entry.get("size", -1))
            or sha256_path(backup) != entry.get("sha256")
        ):
            raise RuntimeError("Simulation recovery backup fingerprint mismatch")
    return manifest


def restore_pre_attempt_output(
    run_store: SimulationRunStore,
    *,
    repo_root: str | Path,
    run_id: str,
) -> dict[str, Any]:
    if not run_store.recovery_manifest_path.is_file():
        return {"restored": False, "reason": "snapshot_not_committed"}
    from .output_store import preserve_legacy_output
    preserve_legacy_output(run_store, Path(repo_root), run_id)
    manifest = _validated_manifest(run_store, run_id=run_id)
    stage_dir = _stage_dir(repo_root, run_id)
    stage_dir.mkdir(parents=True, exist_ok=True)
    expected = {str(entry["path"]): entry for entry in manifest["entries"]}
    for current in _stage_files(stage_dir):
        relative = current.relative_to(stage_dir).as_posix()
        if relative not in expected:
            current.unlink()
    for relative, entry in expected.items():
        backup = run_store.recovery_files_dir / relative
        target = stage_dir / relative
        atomic_copy_file(backup, target)
        if target.stat().st_size != int(entry["size"]) or sha256_path(target) != entry["sha256"]:
            raise RuntimeError("Simulation output restoration verification failed")
    for directory in sorted(
        (path for path in stage_dir.rglob("*") if path.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            pass
    observed = {
        path.relative_to(stage_dir).as_posix(): {
            "size": path.stat().st_size,
            "sha256": sha256_path(path),
        }
        for path in _stage_files(stage_dir)
    }
    expected_fingerprints = {
        relative: {"size": int(entry["size"]), "sha256": str(entry["sha256"])}
        for relative, entry in expected.items()
    }
    if observed != expected_fingerprints:
        raise RuntimeError("Restored Simulation output does not match its manifest")
    if not bool(manifest.get("stage_existed")) and not observed:
        for directory in (stage_dir / "raw", stage_dir / "canonical", stage_dir):
            try:
                directory.rmdir()
            except OSError:
                pass
    return {"restored": True, "files": len(expected)}


def _json_detach(value: Any) -> Any:
    return normalize_report_json(value)


def _assert_no_execution_failures(run_report: Mapping[str, Any]) -> None:
    run_summary = run_report.get("run_summary")
    if not isinstance(run_summary, Mapping):
        raise RuntimeError("Simulation run report has no run_summary")
    failure_count = run_summary.get("execution_failure_count")
    failures = run_summary.get("execution_failures")
    if (
        isinstance(failure_count, bool)
        or not isinstance(failure_count, int)
        or failure_count < 0
        or not isinstance(failures, list)
        or failure_count != len(failures)
    ):
        raise RuntimeError("Simulation execution-failure metadata is invalid")
    if failure_count or failures:
        raise RuntimeError("Simulation run report contains execution failures")

    def assert_clear(entry: Mapping[str, Any], summary_key: str, failures_key: str = "execution_failures") -> None:
        if failures_key in entry and entry[failures_key] != []:
            raise RuntimeError("Simulation nested execution-failure metadata is invalid")
        summary = entry.get(summary_key, {})
        if not isinstance(summary, Mapping):
            raise RuntimeError("Simulation nested execution summary is invalid")
        count = summary.get("execution_failure_count", 0)
        if type(count) is not int or count != 0:
            raise RuntimeError("Simulation nested execution summary contains failures")

    decision_points = run_report.get("decision_points", {})
    if not isinstance(decision_points, Mapping):
        raise RuntimeError("Simulation decision-point report is invalid")
    for dp_report in decision_points.values():
        if not isinstance(dp_report, Mapping):
            raise RuntimeError("Simulation decision-point entry is invalid")
        if dp_report.get("ok") is False:
            raise RuntimeError("Simulation decision point reports failure")
        assert_clear(dp_report, "dp_summary")
        ticks = dp_report.get("ticks", {})
        if not isinstance(ticks, Mapping):
            raise RuntimeError("Simulation tick report is invalid")
        for tick_report in ticks.values():
            if not isinstance(tick_report, Mapping):
                raise RuntimeError("Simulation tick entry is invalid")
            if tick_report.get("ok") is False:
                raise RuntimeError("Simulation tick reports failure")
            assert_clear(tick_report, "tick_summary")
            steps = tick_report.get("steps", {})
            if not isinstance(steps, Mapping):
                raise RuntimeError("Simulation step report is invalid")
            for step_result in steps.values():
                if not isinstance(step_result, Mapping):
                    raise RuntimeError("Simulation step result is invalid")
                if step_result.get("ok") is False:
                    raise RuntimeError("Simulation step reports failure")
                if "failures" in step_result and step_result["failures"] != []:
                    raise RuntimeError("Simulation step contains execution failures")


def _manifest_entry(path: Path, stage_dir: Path) -> dict[str, Any]:
    return {"path": path.relative_to(stage_dir).as_posix(), "size": path.stat().st_size,
            "sha256": sha256_path(path)}


def _verify_reflection_outputs(**kwargs):
    with ExitStack() as stack:
        return _check_reflection_files(stack, **kwargs)


def _check_reflection_files(
    stack: ExitStack, *, capture_path: Path, reflection_path: Path, stage_dir: Path, run_id: str,
    summary: Any, separate_reflection: bool, files: dict[Path, dict[str, Any]],
) -> tuple[dict[str, str], list[str]]:
    """Match writer receipts to the manifest, or validate older exports in full."""
    unpublished: list[str] = []
    receipt_keys = {"raw_sha256", "raw_bytes", "canonical_sha256", "canonical_bytes"}
    if isinstance(summary, Mapping) and receipt_keys.intersection(summary):
        def verified(path: Path, prefix: str, saved: str) -> bool:
            entry = files.get(path)
            digest = summary.get(f"{prefix}_sha256")
            size = summary.get(f"{prefix}_bytes")
            if entry is None and not summary.get(saved) and digest is None and size is None:
                return False
            try:
                # A manifest-verification failure can still produce a diagnostic.
                # The writer deliberately issues no receipt for unchecked bytes.
                if (prefix == "raw" and entry and summary.get(saved) is True and
                        summary.get("canonical_ready") is False and summary.get("saved_canonical") is False and
                        receipt_keys <= summary.keys() and digest is None and size is None):
                    body = stack.enter_context(reflection_view(path))
                    if body.get("run_id") != run_id:
                        raise ValueError("Reflection output run identity mismatch")
                    check_reflection_capture_schema(body)
                elif not (receipt_keys <= summary.keys() and entry and summary.get(saved) is True
                          and digest == entry["sha256"] and type(size) is int and size == entry["size"]):
                    raise ValueError(f"Missing or mismatched Reflection output receipt: {path.name}")
                return True
            except (OSError, ValueError, TypeError):
                if not separate_reflection:
                    raise
                unpublished.append(path.relative_to(stage_dir).as_posix())
                return False

        capture_valid = verified(capture_path, "raw", "saved_raw")
        reflection_valid = verified(reflection_path, "canonical", "saved_canonical")
        if reflection_valid and not (capture_valid and summary.get("canonical_ready") is True):
            if not separate_reflection:
                raise ValueError("Reflection capture is missing or not ready")
            unpublished.append(reflection_path.relative_to(stage_dir).as_posix())
            reflection_valid = False
    else:
        capture_valid = False
        reflection_valid = False
        reflection_body = None
        capture = None
        for path, validator in ((capture_path, check_reflection_capture_schema),
                                (reflection_path, check_reflection_signals_payload)):
            if not path.is_file():
                continue
            try:
                body = stack.enter_context(reflection_view(path))
                if body.get("run_id") != run_id:
                    raise ValueError("Reflection output run identity mismatch")
                validator(body)
                if path == capture_path:
                    capture, capture_valid = body, True
                else:
                    reflection_valid = True
                    reflection_body = body
            except Exception:
                if not separate_reflection:
                    raise
                unpublished.append(path.relative_to(stage_dir).as_posix())
        if separate_reflection and reflection_valid and (
            not capture_valid or not capture.get("readiness", {}).get("canonical_ready")
            or not isinstance(summary, Mapping) or not summary.get("saved_canonical")
            or not isinstance(capture.get("candidate_reflection_payload"), dict)
            or audit_value(reflection_body)[0].fingerprint !=
               audit_value(capture["candidate_reflection_payload"])[0].fingerprint
        ):
            reflection_valid = False
            unpublished.append(reflection_path.relative_to(stage_dir).as_posix())
    if reflection_valid:
        return {"status": "ready", "reason": "Reflection export is ready."}, unpublished
    if capture_path in files:
        return {"status": "diagnostic_only", "reason": "Only a diagnostic capture is available."}, unpublished
    if isinstance(summary, Mapping) and summary.get("enabled") is False:
        return {"status": "disabled", "reason": "Reflection capture was disabled."}, unpublished
    return {"status": "unavailable", "reason": "No Reflection export was produced."}, unpublished


def verify_success_output(
    *,
    repo_root: str | Path,
    step_0_plan: Mapping[str, Any],
    run_report: Mapping[str, Any] | None = None,
    separate_reflection: bool = False,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_config = step_0_plan.get("run_config")
    if not isinstance(run_config, Mapping):
        raise RuntimeError("Frozen Simulation input has no run_config")
    run_id = _validated_run_id(run_config.get("run_id"))
    stage = simulation_engine_stage_paths(repo_root, run_id)
    canonical_plan_path = simulation_engine_step_0_plan_path(repo_root, run_id)
    raw_plan_path = stage.raw_dir / "step_0_plan.json"
    canonical_report_path = simulation_engine_run_report_path(repo_root, run_id)
    raw_report_path = stage.raw_dir / "run_report.json"
    expected_plan = _json_detach(step_0_plan)
    if json_fingerprint(read_json_object(canonical_plan_path)) != json_fingerprint(expected_plan):
        raise RuntimeError("Canonical Simulation step-0 plan differs from frozen input")
    if json_fingerprint(read_json_object(raw_plan_path)) != json_fingerprint(expected_plan):
        raise RuntimeError("Raw Simulation step-0 plan differs from frozen input")
    # Fast path for writer-produced copies. Old noncanonical JSON still compares
    # by compact logical fingerprint before its first byte inventory is captured.
    if evidence is None and run_report is not None:
        from .report_artifacts import read_evidence, receipt_path
        if receipt_path(stage.stage_dir).is_file() and (stage.raw_dir / "computation_complete.json").is_file():
            evidence = read_evidence(stage.stage_dir, run_id, json_fingerprint(expected_plan))
    canonical_hash = sha256_path(canonical_report_path)
    raw_hash = sha256_path(raw_report_path)
    canonical = (evidence["audit"] if evidence and canonical_hash == evidence["audit"].pretty_hash
                 else scan_file(canonical_report_path)[0])
    if raw_hash != canonical_hash:
        raw = scan_file(raw_report_path)[0]
        if raw.fingerprint == canonical.fingerprint and evidence and evidence["strict_bytes"]:
            raise RuntimeError("Raw and canonical Simulation run reports differ: byte fingerprint mismatch")
        if raw.fingerprint != canonical.fingerprint:
            raise RuntimeError("Raw and canonical Simulation run reports differ: " + differing_path(
                file_events(raw_report_path), file_events(canonical_report_path)))
    canonical_report = canonical.projection
    if canonical_report.get("run_id") != run_id or canonical_report.get("status") != "success":
        raise RuntimeError("Simulation run report is not a successful matching run")
    _assert_no_execution_failures(canonical_report)
    if evidence and (canonical.fingerprint != evidence["report_fingerprint"] or
                     (evidence["strict_bytes"] and canonical_hash != evidence["audit"].pretty_hash)):
        raise RuntimeError("Persisted Simulation report differs from processor return value: " +
                           differing_path(file_events(stage.raw_dir / "computation_complete.json", embedded=True),
                                          file_events(canonical_report_path)))
    if run_report is not None and audit_value(run_report)[0].fingerprint != canonical.fingerprint:
        raise RuntimeError("Persisted Simulation report differs from processor return value: " +
                           differing_path(value_events(run_report, source_order=True), file_events(canonical_report_path)))

    capture_path = simulation_engine_reflection_signals_capture_path(repo_root, run_id)
    reflection_path = simulation_engine_reflection_signals_path(repo_root, run_id)
    files = {path: _manifest_entry(path, stage.stage_dir) for path in _stage_files(stage.stage_dir)}
    if (files[canonical_report_path]["sha256"] != canonical_hash or
            files[raw_report_path]["sha256"] != raw_hash):
        raise ValueError("Simulation report changed during verification")
    summary = canonical_report.get("run_summary", {}).get("reflection_ingestion", {})
    reflection, unpublished = _verify_reflection_outputs(
        capture_path=capture_path, reflection_path=reflection_path, stage_dir=stage.stage_dir,
        run_id=run_id, summary=summary, separate_reflection=separate_reflection, files=files,
    )
    # A killed older writer may leave its named temporary in the retained stage.
    # Keep unknown files and retain known partials for diagnostics.
    writer_targets = {canonical_plan_path, raw_plan_path, canonical_report_path, raw_report_path,
                      stage.raw_dir / "computation_complete.json", capture_path, reflection_path}
    for path in files:
        match = re.fullmatch(r"\.(.+)\.[a-z0-9_]{8}\.tmp", path.name)
        if match and path.with_name(match[1]) in writer_targets:
            unpublished.append(path.relative_to(stage.stage_dir).as_posix())
    return {
        "schema_version": "simulation_output_manifest.v1",
        "run_id": run_id,
        "files": list(files.values()),
        "reflection": reflection,
        "unpublished_files": unpublished,
        "paths": {
            "canonical_step_0_plan": str(canonical_plan_path.resolve()),
            "raw_step_0_plan": str(raw_plan_path.resolve()),
            "canonical_run_report": str(canonical_report_path.resolve()),
            "raw_run_report": str(raw_report_path.resolve()),
            # Retained diagnostic downloads remain available even if publication was refused.
            "reflection_capture": str(capture_path.resolve()) if capture_path in files else None,
            "canonical_reflection_signals": (
                str(reflection_path.resolve()) if reflection["status"] == "ready" else None
            ),
        },
    }


def _terminal_result(
    run_store: SimulationRunStore,
    *,
    status: str,
    error: dict[str, Any] | None,
    output_manifest: dict[str, Any] | None,
    restoration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = run_store.read_state()
    result = {
        "schema_version": "simulation_worker_result.v1",
        "attempt_id": state.attempt_id,
        "project_id": state.project_id,
        "run_id": state.run_id,
        "status": status,
        "input_fingerprint": state.input_fingerprint,
        "error": error,
        "output_manifest": output_manifest,
        "paths": dict((output_manifest or {}).get("paths") or {}),
        "restoration": restoration,
    }
    run_store.write_result(result)
    return result


def _finalize_interrupted(
    run_store: SimulationRunStore,
    *,
    repo_root: str | Path,
    run_id: str,
    cancelled: bool,
    error: BaseException,
) -> None:
    with run_store.finalize_lock():
        state = run_store.read_state()
        if state.is_terminal:
            return
        restoration = restore_pre_attempt_output(
            run_store,
            repo_root=repo_root,
            run_id=run_id,
        )
        status = "cancelled" if cancelled else "failed"
        error_payload = {
            "type": status,
            "message": (
                "Simulation cancelled by the user."
                if cancelled
                else safe_error(error)
            ),
        }
        _terminal_result(
            run_store,
            status=status,
            error=error_payload,
            output_manifest=None,
            restoration=restoration,
        )
        run_store.record_progress(
            status,
            state_changes={
                "status": status,
                "phase": status,
                "finished_at": utc_now_iso(),
                "error": error_payload,
            },
        )
        project_progress_phase(run_store, status)


def _run_legacy_simulation_attempt(run_store: SimulationRunStore) -> None:
    from simulation_engine.runtime import (
        simulation_engine_v1_active_dev as simulation_engine_module,
    )

    state = run_store.read_state()
    payload = run_store.read_input(expected_fingerprint=state.input_fingerprint)
    if (
        payload.get("attempt_id") != state.attempt_id
        or payload.get("project_id") != state.project_id
        or payload.get("worker_instance_id") != state.worker_instance_id
    ):
        raise RuntimeError("Simulation worker input identity mismatch")
    repo_root = Path(str(payload.get("repo_root") or "")).resolve()
    runtime_root = Path(str(payload.get("runtime_root") or "")).resolve()
    step_0_plan = payload["step_0_plan"]
    run_config = step_0_plan.get("run_config")
    if not isinstance(run_config, dict):
        raise RuntimeError("Simulation worker input has no run_config")
    run_id = _validated_run_id(run_config.get("run_id"))
    if run_id != state.run_id:
        raise RuntimeError("Simulation worker run identity mismatch")
    domain_locks = runtime_root / "simulation_headless" / "domain_locks"
    domain_locks.mkdir(parents=True, exist_ok=True)
    execution_lock = FileLock(str(domain_locks / f"{run_id}.lock"), timeout=30)

    try:
        with execution_lock:
            if run_store.read_state().is_terminal:
                return
            try:
                project_progress_phase(run_store, "preparing_output")
                snapshot_pre_attempt_output(
                    run_store,
                    repo_root=repo_root,
                    run_id=run_id,
                )
                if run_store.cancellation_requested():
                    raise KeyboardInterrupt("Simulation cancellation requested")
                project_progress_phase(run_store, "preparing_processor")
                run_store.record_progress(
                    "running",
                    state_changes={"status": "running", "phase": "processor"},
                )

                # Computation parity boundary: this is intentionally the exact
                # invocation previously owned by the Streamlit UI.
                processor_obj = simulation_engine_module.processor(
                    step_0_plan=step_0_plan,
                    dashboard=None,
                )
                run_report = processor_obj.run()

                if run_store.cancellation_requested():
                    raise KeyboardInterrupt("Simulation cancellation requested")
                project_progress_phase(run_store, "verifying_output")
                run_store.record_progress(
                    "verifying",
                    state_changes={"status": "running", "phase": "verifying"},
                )
                output_manifest = verify_success_output(
                    repo_root=repo_root,
                    step_0_plan=step_0_plan,
                    run_report=run_report,
                )
                project_progress_phase(run_store, "publishing_output")
                with run_store.finalize_lock():
                    _terminal_result(
                        run_store,
                        status="completed",
                        error=None,
                        output_manifest=output_manifest,
                    )
                    run_store.record_progress(
                        "completed",
                        state_changes={
                            "status": "completed",
                            "phase": "completed",
                            "finished_at": utc_now_iso(),
                            "error": None,
                            "output_manifest": output_manifest,
                        },
                    )
                    project_progress_phase(run_store, "completed")
            except KeyboardInterrupt as exc:
                _finalize_interrupted(
                    run_store,
                    repo_root=repo_root,
                    run_id=run_id,
                    cancelled=run_store.cancellation_requested(),
                    error=exc,
                )
            except BaseException as exc:
                _finalize_interrupted(
                    run_store,
                    repo_root=repo_root,
                    run_id=run_id,
                    cancelled=run_store.cancellation_requested(),
                    error=exc,
                )
    except BaseException as exc:
        # Lock acquisition and failures before the protected execution body do
        # not mutate public artifacts. If a snapshot exists, recovery remains
        # idempotent and is retried here.
        _finalize_interrupted(
            run_store,
            repo_root=repo_root,
            run_id=run_id,
            cancelled=run_store.cancellation_requested(),
            error=exc,
        )


def finalize_retained_output(run_store: SimulationRunStore, repo_root: Path,
                             run_report: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verify, publish and commit, under the caller's domain/finalize locks."""
    from .output_store import artifact_root, capture_completion, evidence_path, read_computation, publish_output
    state = run_store.read_state()
    payload = run_store.read_input(expected_fingerprint=state.input_fingerprint)
    if Path(payload["repo_root"]).resolve() != Path(repo_root).resolve():
        raise ValueError("Finalization repository differs from frozen input")
    capture_completion(run_store)
    evidence = read_computation(run_store)
    if run_report is not None and evidence["report_fingerprint"] != audit_value(run_report)[0].fingerprint:
        raise ValueError("Completed computation differs from processor return value: "
                         + differing_path(value_events(run_report, source_order=True), file_events(
                             evidence_path(run_store), embedded=True)))
    run_store.record_progress("verifying", state_changes={"status": "running", "phase": "verifying"})
    project_progress_phase(run_store, "verifying_output")
    manifest = verify_success_output(
        repo_root=artifact_root(run_store), step_0_plan=payload["step_0_plan"],
        evidence=evidence, separate_reflection=True,
    )
    manifest["storage"] = "attempt.v1"
    # The independently verified report is available even if publication fails.
    run_store.update_state(output_manifest=manifest)
    run_store.record_progress("publishing", state_changes={"phase": "publishing"})
    project_progress_phase(run_store, "publishing_output")
    publish_output(run_store, repo_root, manifest)
    existing = read_json_object(run_store.result_path) if run_store.result_path.exists() else None
    if existing is None:
        _terminal_result(run_store, status="completed", error=None, output_manifest=manifest)
    elif existing.get("status") != "completed" or existing.get("output_manifest") != manifest:
        raise ValueError("Existing terminal result differs from retained output")
    run_store.record_progress("completed", state_changes={
        "status": "completed", "phase": "completed", "finished_at": utc_now_iso(),
        "error": None, "output_manifest": manifest,
    })
    project_progress_phase(run_store, "completed")
    return manifest


def fail_retained_attempt(run_store: SimulationRunStore, error: BaseException) -> None:
    from .output_store import artifact_root, capture_completion, evidence_path
    state = run_store.read_state()
    if state.is_terminal or run_store.result_path.exists():
        # A committed completion result wins over a later state/progress failure.
        return
    cancelled = run_store.cancellation_requested()
    has_evidence = evidence_path(run_store).is_file()
    recoverable = False
    if has_evidence:
        try:
            capture_completion(run_store)
            recoverable = True
        except Exception:
            pass
    category = ("publication_failure" if state.phase == "publishing" else
                "verification_failure" if has_evidence or state.phase == "verifying" else
                "execution_failure")
    status = "cancelled" if cancelled else "failed"
    error_payload = {"type": "cancelled" if cancelled else category,
                     "message": safe_error(error), "finalization_available": recoverable,
                     "output_retained": True}
    manifest = state.output_manifest
    if not manifest:
        # Partial or invalid captures are still useful diagnostics. Fingerprint
        # their bytes, but never claim a successful report or canonical export.
        try:
            root = artifact_root(run_store)
            stage = _stage_dir(root, state.run_id)
            capture = simulation_engine_reflection_signals_capture_path(root, state.run_id)
            if capture in _stage_files(stage):
                manifest = {
                    "schema_version": "simulation_output_manifest.v1",
                    "storage": "attempt.v1", "run_id": state.run_id,
                    "files": [{"path": capture.relative_to(stage).as_posix(),
                               "size": capture.stat().st_size, "sha256": sha256_path(capture)}],
                    "paths": {"reflection_capture": str(capture.resolve())},
                    "reflection": {"status": "diagnostic_only", "reason": "Unpublished diagnostic capture."},
                }
        except (OSError, ValueError):
            pass
    _terminal_result(run_store, status=status, error=error_payload,
                     output_manifest=manifest)
    run_store.record_progress(status, state_changes={
        "status": status, "phase": status, "finished_at": utc_now_iso(), "error": error_payload,
        "output_manifest": manifest,
    })
    project_progress_phase(run_store, status)


def run_simulation_attempt(
    run_store: SimulationRunStore,
    *,
    worker_identity: Any = None,
) -> None:
    if run_store.read_state().is_terminal:
        return
    payload = run_store.read_input()
    if payload.get("continuation"):
        _run_continuation_simulation_attempt(run_store, payload, worker_identity)
        return
    if payload.get("output_layout") != "attempt.v1":
        _run_legacy_simulation_attempt(run_store)
        return
    from .output_store import artifact_root, prepare_finalization
    state = run_store.read_state()
    if any(payload.get(key) != getattr(state, key) for key in
           ("attempt_id", "project_id", "run_id", "worker_instance_id", "input_fingerprint")):
        raise ValueError("Simulation worker input identity mismatch")
    repo_root = Path(payload["repo_root"]).resolve()
    domain = Path(payload["runtime_root"]) / "simulation_headless" / "domain_locks"
    domain.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(domain / f"{_validated_run_id(state.run_id)}.lock"), timeout=30):
            if run_store.read_state().is_terminal:
                return  # Another worker may have finished while we waited.
            try:
                if run_store.cancellation_requested():
                    raise KeyboardInterrupt("Simulation cancelled by the user.")
                if payload.get("operation", "simulate") == "finalize_only":
                    run_report = None
                    source_id = _validated_run_id(payload.get("source_attempt_id"))
                    source = SimulationRunStore(run_store.run_dir.parent / source_id)
                    run_store.record_progress("verifying", state_changes={"status": "running", "phase": "verifying"})
                    project_progress_phase(run_store, "verifying_output")
                    prepare_finalization(run_store, source)
                else:
                    from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
                    project_progress_phase(run_store, "preparing_output")
                    run_store.record_progress("running", state_changes={"status": "running", "phase": "processor"})
                    project_progress_phase(run_store, "preparing_processor")
                    run_report = runtime.processor(step_0_plan=payload["step_0_plan"], dashboard=None,
                                                   artifact_repo_root=artifact_root(run_store)).run()
                if run_store.cancellation_requested():
                    raise KeyboardInterrupt("Simulation cancelled by the user.")
                with run_store.finalize_lock():
                    finalize_retained_output(run_store, repo_root, run_report)
                    cleanup_completed(run_store)
            except BaseException as exc:
                from .output_store import restore_publication_gap
                try:
                    restore_publication_gap(run_store, repo_root)
                except Exception:
                    pass  # Journal and retained previous directory allow later recovery.
                with run_store.finalize_lock():
                    fail_retained_attempt(run_store, exc)
    except BaseException as exc:
        # In particular a domain-lock timeout never touches published output.
        with run_store.finalize_lock():
            fail_retained_attempt(run_store, exc)


def _continuation_handoff(
    run_store: SimulationRunStore,
    *,
    status: str,
    error: dict[str, Any] | None = None,
) -> None:
    """Commit a continuation handoff state (Paused / Waiting / Attention)."""
    with run_store.finalize_lock():
        state = run_store.read_state()
        if state.is_terminal:
            return
        changes: dict[str, Any] = {"status": status, "phase": status}
        if error is not None:
            changes["error"] = error
        if status == "paused":
            changes["pause_requested"] = False
        run_store.record_progress(status, state_changes=changes)
        project_progress_phase(run_store, status)


def _run_continuation_simulation_attempt(
    run_store: SimulationRunStore,
    payload: Mapping[str, Any],
    worker_identity: Any,
) -> None:
    """Execute one resumable owner session against the durable store."""
    from simulation_engine.continuation import (
        ContinuationController,
        ContinuationStore,
        NeedsAttentionError,
        ProviderSuspension,
        StateIntegrityError,
        UnsupportedRestoreContractError,
    )
    from .output_store import artifact_root

    state = run_store.read_state()
    repo_root = Path(str(payload.get("repo_root") or "")).resolve()
    continuation_payload = payload["continuation"]
    store_path = Path(str(continuation_payload["store_path"]))
    lineage_id = str(continuation_payload["lineage_id"])
    runtime_root = Path(str(payload.get("runtime_root") or "")).resolve()
    domain = runtime_root / "simulation_headless" / "domain_locks"
    domain.mkdir(parents=True, exist_ok=True)
    controller: Any = None
    store: Any = None
    try:
        with FileLock(str(domain / f"{_validated_run_id(state.run_id)}.lock"), timeout=30):
            if run_store.read_state().is_terminal:
                return
            if run_store.cancellation_requested():
                raise KeyboardInterrupt("Simulation cancelled before execution.")
            store = ContinuationStore(store_path, create=False)
            def pause_probe():
                if run_store.cancellation_requested():
                    raise KeyboardInterrupt("Simulation cancelled by the user.")
                return run_store.pause_requested()
            controller = ContinuationController(
                store,
                lineage_id=lineage_id,
                engine_root=(repo_root / "simulation_engine" if (repo_root / "simulation_engine").is_dir()
                             else repo_root / "sim" / "simulation_engine"),
                pause_probe=pause_probe,
                worker_identity=(
                    worker_identity.to_dict() if worker_identity is not None else None
                ),
            )
            # Launch-before-registration: a stale unregistered child from a
            # superseded launch exits before any scientific work.
            controller.verify_launch_intent(str(state.worker_instance_id))
            if worker_identity is not None:
                controller.register_worker(worker_identity.to_dict())
            controller.begin_owner_session()
            run_store.record_progress(
                "running",
                state_changes={
                    "status": "running",
                    "phase": "processor",
                    "worker_identity": worker_identity,
                },
            )
            project_progress_phase(run_store, "preparing_processor")
            from simulation_engine.runtime import (
                simulation_engine_v1_active_dev as runtime,
            )

            processor_obj = runtime.processor(
                step_0_plan=payload["step_0_plan"],
                dashboard=None,
                artifact_repo_root=artifact_root(run_store),
                continuation=controller,
            )
            run_report = processor_obj.run()
            if run_store.cancellation_requested():
                raise KeyboardInterrupt("Simulation cancelled by the user.")
            project_progress_phase(run_store, "verifying_output")
            with run_store.finalize_lock():
                controller.create_backup()
                controller.end_owner_session(reason="completed")
                controller = None
                finalize_retained_output(run_store, repo_root, run_report)
                cleanup_completed(run_store)
    except ProviderSuspension as suspension:
        # Quiescent release: the store owns the cursor; the attempt hands off.
        kind = str(getattr(suspension, "kind", "paused"))
        _continuation_handoff(
            run_store,
            status="paused" if kind == "paused" else "waiting_provider",
            error=None if kind == "paused" else {
                "type": "waiting_provider",
                "message": "Provider retry allowance exhausted; state retained.",
                "detail": dict(getattr(suspension, "detail", {}) or {}),
            },
        )
    except (NeedsAttentionError, StateIntegrityError, UnsupportedRestoreContractError) as attention:
        category = getattr(attention, "category", None) or (
            "state_integrity_error" if isinstance(attention, StateIntegrityError)
            else "unsupported_restore_contract"
        )
        _continuation_handoff(
            run_store,
            status="needs_attention",
            error={
                "type": "needs_attention",
                "category": str(category),
                "message": str(attention)[:1000],
                "detail": dict(getattr(attention, "detail", {}) or {}),
            },
        )
    except KeyboardInterrupt:
        with run_store.finalize_lock():
            if not run_store.read_state().is_terminal:
                cancelled_payload = {
                    "type": "cancelled",
                    "message": "Simulation cancelled by the user.",
                }
                run_store.record_progress(
                    "cancelled",
                    state_changes={
                        "status": "cancelled",
                        "phase": "cancelled",
                        "finished_at": utc_now_iso(),
                        "error": cancelled_payload,
                    },
                )
                project_progress_phase(run_store, "cancelled")
    except BaseException as exc:
        # Structural failure around the protected body. A caught failure runs
        # this handler, so finish or reverse an interrupted publication rename
        # pair first, mirroring the non-continuation attempt path. Process
        # death runs no handler: the journal remains the recovery mechanism.
        try:
            from .output_store import restore_publication_gap

            restore_publication_gap(run_store, repo_root)
        except Exception:
            pass  # Journal and retained previous directory allow later recovery.
        # The standard retained-attempt failure path preserves diagnostics.
        with run_store.finalize_lock():
            fail_retained_attempt(run_store, exc)
    finally:
        if controller is not None and store is not None:
            session = store.owner_session()
            if session is not None:
                try:
                    controller.end_owner_session(reason="session_exit")
                except Exception:
                    pass
        if store is not None:
            try:
                store.close()
            except Exception:
                pass


__all__ = [
    "restore_pre_attempt_output",
    "run_simulation_attempt",
    "safe_error",
    "snapshot_pre_attempt_output",
    "verify_success_output",
]
