"""Permanent survey deletion, with minimal tombstones and resumable cleanup."""
from pathlib import Path
import shutil

from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object
from pre_simulation.shared.worker_runtime.process_manager import worker_liveness
from pre_simulation.shared.project_manager.activity_lease import activity_lease_path, release_project_activity_lease
from pre_simulation.pathway_builder.profile_chat.headless.models import ProfileChatWorkerIdentity
from .store import SurveyStore, TERMINAL, WORKER_MODULE, ACTIVITY_KIND, safe_id, now


class SurveyDeleted(RuntimeError):
    """A previously selected survey has been deleted in this or another session."""


def confined_path(root, *parts):
    root = Path(root).resolve()
    path = root.joinpath(*parts)
    for candidate in (path, *path.parents):
        if candidate == root:
            break
        if candidate.is_symlink():
            raise ValueError("Survey deletion cannot follow symbolic links.")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Invalid survey storage path.")
    return path


def marker_path(root, sim_id):
    return confined_path(root, "deleted", safe_id(sim_id) + ".json")


def ensure_visible(root, sim_id):
    if marker_path(root, sim_id).exists():
        raise SurveyDeleted("This survey was deleted. Select another survey or prepare a new one.")
    return confined_path(root, "runs", safe_id(sim_id))


def _marker(root, project_id, sim_id):
    data = read_json_object(marker_path(root, sim_id))
    if (data.get("schema_version") != "pathway_survey_deletion.v1"
            or data.get("project_id") != project_id or data.get("sim_id") != sim_id
            or data.get("status") not in {"pending", "completed"}):
        raise ValueError("Invalid survey deletion record.")
    safe_id(data["attempt_id"])
    return data


def _eligibility(project_store, project_id, root, sim_id, state):
    if state.get("project_id") != project_id or state.get("sim_id") != sim_id:
        raise ValueError("Survey identity mismatch.")
    if state["status"] not in TERMINAL:
        return {"allowed": False, "reason": ("Discard the prepared survey before deleting it."
            if state["status"] == "awaiting_review" else "Stop the survey and wait for its workers to finish before deleting it.")}
    directory = confined_path(root, "runs", sim_id)
    attempts = confined_path(root, "runs", sim_id, "attempts")
    records = {}
    for path in attempts.iterdir() if attempts.exists() else []:
        if not path.is_dir():
            continue
        safe_id(path.name)
        saved = read_json_object(confined_path(root, "runs", sim_id, "attempts", path.name, "state.json"))
        records[path.name] = [saved]
    # Check both copies: launch and worker identity publication can race.
    records.setdefault(state["attempt_id"], []).append(state)
    lease_path = activity_lease_path(project_store.project_dir(project_id), ACTIVITY_KIND)
    if lease_path.exists():
        lease = read_json_object(lease_path)
        if lease.get("operation_id") == sim_id:
            aid = safe_id(lease["attempt_id"])
            records.setdefault(aid, []).append(lease)
    for aid, copies in records.items():
        identities = [copy["worker_identity"] for copy in copies if copy.get("worker_identity")]
        if not identities:
            never_started = any(copy.get("status") == "failed" and (copy.get("launch_failed") is True or
                copy.get("error") == "Could not start the survey worker. Retry the run.") for copy in copies)
            if never_started:
                continue
            return {"allowed": False, "reason": "Worker shutdown could not be verified. Reload after the worker has stopped."}
        for raw in identities:
            identity = ProfileChatWorkerIdentity.from_dict(raw)
            if identity.attempt_id != aid:
                raise ValueError("Survey worker identity mismatch.")
            health = worker_liveness(identity, expected_module=WORKER_MODULE, run_dir=directory / "attempts" / aid)
            if health.status != "dead":
                return {"allowed": False, "reason": ("The survey worker is still shutting down. Reload in a moment."
                    if health.status == "alive" else "Worker shutdown could not be verified. Reload after the worker has stopped.")}
    return {"allowed": True, "reason": None}


def survey_deletion_status(project_store, project_id, sim_id):
    from .api import survey_root
    root = survey_root(project_store, project_id)
    try:
        directory = ensure_visible(root, sim_id)
        return _eligibility(project_store, project_id, root, sim_id, SurveyStore(directory).state())
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return {"allowed": False, "reason": "Survey or worker status is unavailable. Reload before deleting it."}


def _clear_references(project_store, project_id, root, marker):
    sim_id = marker["sim_id"]
    lease_path = activity_lease_path(project_store.project_dir(project_id), ACTIVITY_KIND)
    if lease_path.exists():
        lease = read_json_object(lease_path)
        if lease.get("operation_id") == sim_id:
            if not release_project_activity_lease(project_store.project_dir(project_id), kind=ACTIVITY_KIND,
                    operation_id=sim_id, attempt_id=lease["attempt_id"]):
                raise RuntimeError("Survey activity cleanup is incomplete. Reload to retry deletion cleanup.")
    active = confined_path(root, "active.json")
    if active.exists() and read_json_object(active).get("sim_id") == sim_id:
        active.unlink()
    for command in confined_path(root, "submissions").glob("*.json"):
        command = confined_path(root, "submissions", command.name)
        if read_json_object(command).get("sim_id") == sim_id:
            atomic_write_json(command, {"sim_id": sim_id, "deleted": True})


def _finish_delete(project_store, project_id, root, marker):
    sim_id = marker["sim_id"]
    source = confined_path(root, "runs", sim_id)
    staging = confined_path(root, ".deleting", sim_id)
    if source.exists():
        with SurveyStore(source).lock():
            _clear_references(project_store, project_id, root, marker)
            staging.parent.mkdir(parents=True, exist_ok=True)
            if staging.exists():
                raise RuntimeError("Conflicting survey deletion directories.")
            source.rename(staging)
    else:
        _clear_references(project_store, project_id, root, marker)
    if staging.exists():
        shutil.rmtree(staging)
    atomic_write_json(marker_path(root, sim_id), {**marker, "status": "completed"})


def delete_survey(project_store, project_id, sim_id, expected_attempt_id):
    from .api import survey_root, _project_lock
    root = survey_root(project_store, project_id)
    safe_id(sim_id)
    safe_id(expected_attempt_id)
    with _project_lock(root):
        path = marker_path(root, sim_id)
        if path.exists():
            marker = _marker(root, project_id, sim_id)
            if marker["attempt_id"] != expected_attempt_id:
                raise RuntimeError("The survey attempt changed. Reload before deleting it.")
            if marker["status"] == "completed":
                return
        else:
            store = SurveyStore(ensure_visible(root, sim_id))
            with store.lock():
                state = store.assert_owner(expected_attempt_id)
                eligibility = _eligibility(project_store, project_id, root, sim_id, state)
                if not eligibility["allowed"]:
                    raise RuntimeError(eligibility["reason"])
                marker = {"schema_version": "pathway_survey_deletion.v1", "project_id": project_id,
                          "sim_id": sim_id, "attempt_id": expected_attempt_id, "status": "pending", "deleted_at": now()}
                # Commit the command before cleanup. Commands/readers cannot revive it.
                atomic_write_json(path, marker)
        _finish_delete(project_store, project_id, root, marker)


def resume_survey_deletions(project_store, project_id):
    """Screen-entry maintenance; return errors without hiding incomplete cleanup."""
    from .api import survey_root, _project_lock
    root = survey_root(project_store, project_id)
    errors = []
    with _project_lock(root):
        for path in confined_path(root, "deleted").glob("*.json"):
            try:
                marker = _marker(root, project_id, path.stem)
                if marker["status"] == "pending":
                    _finish_delete(project_store, project_id, root, marker)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                errors.append(f"Survey deletion cleanup is incomplete for {path.stem}: {exc}")
    return errors
