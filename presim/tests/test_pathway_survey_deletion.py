import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from pre_simulation.pathway_builder.survey import api, deletion
from pre_simulation.pathway_builder.survey.deletion_ui import clear_survey_session
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object
from pre_simulation.shared.project_manager.activity_lease import activity_lease_path
from test_pathway_survey import setup_run


def stopped(tmp_path, monkeypatch, status="completed"):
    project, pid, store, payload, args = setup_run(tmp_path, monkeypatch, n=1)
    aid = store.state()["attempt_id"]
    identity = dict(attempt_id=aid, worker_instance_id="test", pid=99999999,
                    process_create_time=1.0, host_boot_time=1.0)
    store.update(aid, status=status, worker_identity=identity)
    monkeypatch.setattr(deletion, "worker_liveness", lambda *a, **kw: SimpleNamespace(status="dead"))
    return project, pid, store, payload, args


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_delete_all_survey_data_and_preserve_source(tmp_path, monkeypatch, status):
    project, pid, store, payload, args = stopped(tmp_path, monkeypatch, status)
    sid, aid = payload["sim_id"], payload["attempt_id"]
    source = store.directory.parents[2] / "published-source.txt"
    source.write_text("source profiles and Pathway publication")
    atomic_write_json(store.directory / "agents/a.json", {"private": "answer and evidence"})
    atomic_write_json(store.attempt_dir() / "progress/response_previews/a.json", {"text": "private output"})
    root = api.survey_root(project, pid)
    assert api.survey_deletion_status(project, pid, sid)["allowed"]
    api.delete_survey(project, pid, sid, aid)
    assert not store.directory.exists()
    assert source.read_text() == "source profiles and Pathway publication"
    assert api.list_surveys(project, pid) == [] and api.active_survey(project, pid) is None
    assert not activity_lease_path(project.project_dir(pid), "pathway_survey").exists()
    marker = read_json_object(deletion.marker_path(root, sid))
    assert marker["status"] == "completed" and "private" not in json.dumps(marker)
    commands = [read_json_object(p) for p in (root / "submissions").glob("*.json")]
    assert commands == [{"sim_id": sid, "deleted": True}]
    api.delete_survey(project, pid, sid, aid)
    with pytest.raises(api.SurveyDeleted):
        api.read_survey_view(project, pid, sid)
    with pytest.raises(api.SurveyDeleted):
        store.update(aid, status="running")
    with pytest.raises(api.SurveyDeleted):
        api.retry_survey(project, pid, sid, aid)
    submission = next((root / "submissions").glob("*.json")).stem
    with pytest.raises(api.SurveyDeleted):
        api.start_survey(project, **args, submission_id=submission)


@pytest.mark.parametrize("status", ["queued", "running", "awaiting_review"])
def test_active_or_prepared_survey_cannot_be_deleted(tmp_path, monkeypatch, status):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch, status)
    assert not api.survey_deletion_status(project, pid, payload["sim_id"])["allowed"]
    with pytest.raises(RuntimeError):
        api.delete_survey(project, pid, payload["sim_id"], payload["attempt_id"])
    assert store.directory.exists()


@pytest.mark.parametrize("health", ["alive", "unknown"])
def test_old_attempt_worker_blocks_deletion(tmp_path, monkeypatch, health):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch)
    old = {**store.state(), "attempt_id": "attempt_old"}
    old["worker_identity"] = {**old["worker_identity"], "attempt_id": "attempt_old"}
    atomic_write_json(store.directory / "attempts/attempt_old/state.json", old)
    monkeypatch.setattr(deletion, "worker_liveness", lambda identity, **kw:
                        SimpleNamespace(status=health if identity.attempt_id == "attempt_old" else "dead"))
    assert not api.survey_deletion_status(project, pid, payload["sim_id"])["allowed"]
    with pytest.raises(RuntimeError):
        api.delete_survey(project, pid, payload["sim_id"], payload["attempt_id"])


def test_unknown_identity_blocked_but_proven_launch_failure_can_be_deleted(tmp_path, monkeypatch):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch, "failed")
    store.update(payload["attempt_id"], worker_identity=None)
    assert not api.survey_deletion_status(project, pid, payload["sim_id"])["allowed"]
    store.update(payload["attempt_id"], launch_failed=True)
    api.delete_survey(project, pid, payload["sim_id"], payload["attempt_id"])
    assert not store.directory.exists()


def test_real_launch_failure_is_marked_deletable(tmp_path, monkeypatch):
    project, pid, store, payload, args = stopped(tmp_path, monkeypatch, "failed")
    def failed(**kwargs):
        raise OSError("no process started")
    monkeypatch.setattr(api, "launch_detached_worker", failed)
    with pytest.raises(OSError):
        api.start_survey(project, **args, submission_id="new_launch_failure")
    root = api.survey_root(project, pid)
    sid = read_json_object(root / "submissions/new_launch_failure.json")["sim_id"]
    failed_store = api.get_store(project, pid, sid)
    state = failed_store.state()
    assert state["launch_failed"] is True
    api.delete_survey(project, pid, sid, state["attempt_id"])
    assert not failed_store.directory.exists()


def test_interrupted_cleanup_is_hidden_and_resumed_without_success_claim(tmp_path, monkeypatch):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch)
    sid, aid = payload["sim_id"], payload["attempt_id"]
    root = api.survey_root(project, pid)
    with monkeypatch.context() as m:
        m.setattr(deletion.shutil, "rmtree", lambda *a: (_ for _ in ()).throw(OSError("disk busy")))
        with pytest.raises(OSError, match="disk busy"):
            api.delete_survey(project, pid, sid, aid)
        assert read_json_object(deletion.marker_path(root, sid))["status"] == "pending"
        assert api.list_surveys(project, pid) == []
        assert api.resume_survey_deletions(project, pid)
    assert api.resume_survey_deletions(project, pid) == []
    assert not (root / ".deleting" / sid).exists()
    assert read_json_object(deletion.marker_path(root, sid))["status"] == "completed"


def test_crash_before_staging_resumes_and_preserves_unrelated_references(tmp_path, monkeypatch):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch)
    root = api.survey_root(project, pid)
    other = {"sim_id": "sim_other"}
    atomic_write_json(root / "active.json", other)
    atomic_write_json(root / "submissions/other.json", other)
    lease_path = activity_lease_path(project.project_dir(pid), "pathway_survey")
    atomic_write_json(lease_path, {"operation_id": "sim_other", "attempt_id": "attempt_other"})
    with monkeypatch.context() as m:
        m.setattr(deletion, "_finish_delete", lambda *a: (_ for _ in ()).throw(OSError("interrupted")))
        with pytest.raises(OSError):
            api.delete_survey(project, pid, payload["sim_id"], payload["attempt_id"])
    assert store.directory.exists()
    assert api.resume_survey_deletions(project, pid) == []
    assert read_json_object(root / "active.json") == other
    assert read_json_object(root / "submissions/other.json") == other
    assert read_json_object(lease_path)["operation_id"] == "sim_other"


def test_stale_confirmation_and_path_escape(tmp_path, monkeypatch):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError):
        api.delete_survey(project, pid, payload["sim_id"], "attempt_stale")
    with pytest.raises(ValueError):
        api.delete_survey(project, pid, "../outside", payload["attempt_id"])
    root = api.survey_root(project, pid)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep")
    (root / "runs/sim_link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        api.delete_survey(project, pid, "sim_link", payload["attempt_id"])
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize("winner", ["delete", "retry"])
def test_retry_delete_serialization(tmp_path, monkeypatch, winner):
    project, pid, store, payload, _ = stopped(tmp_path, monkeypatch, "failed")
    entered, release = Event(), Event()
    target = "_eligibility" if winner == "delete" else "_launch"
    module = deletion if winner == "delete" else api
    original = getattr(module, target)
    def pause(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, target, pause)
    calls = {"delete": lambda: api.delete_survey(project, pid, payload["sim_id"], payload["attempt_id"]),
             "retry": lambda: api.retry_survey(project, pid, payload["sim_id"], payload["attempt_id"])}
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(calls[winner])
        assert entered.wait(3)
        second = pool.submit(calls["retry" if winner == "delete" else "delete"])
        release.set()
        first.result()
        with pytest.raises(RuntimeError):
            second.result()


def test_session_cleanup_is_scoped_and_preserves_composer():
    session = {"survey_selected_sim:1:run": "sim_one", "survey_pending_sim:1": "sim_one",
               "survey_live:sim_one:attempt": {}, "survey_question:sim_one": "Q1",
               "survey_progress:sim_one:attempt:A": {}, "survey_checkpoint_marker:sim_one": 2,
               "survey_completed_run:1": "run", "survey_live:sim_one_more:attempt": {},
               "composer": "Keep my questions", "survey_live:sim_two:attempt": {}}
    clear_survey_session(session, "sim_one")
    assert session == {"survey_completed_run:1": "run", "survey_live:sim_one_more:attempt": {},
                       "composer": "Keep my questions", "survey_live:sim_two:attempt": {}}
