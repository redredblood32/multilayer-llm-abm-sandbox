"""Read/command boundary for survey runs, independent of Streamlit."""
from __future__ import annotations

import copy
import random
from pathlib import Path
from uuid import uuid4

import psutil
from filelock import FileLock
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint
from pre_simulation.shared.worker_runtime.process_manager import launch_detached_worker, worker_liveness, current_host_boot_time
from pre_simulation.shared.project_manager.activity_lease import (
    create_project_activity_lease, attach_project_activity_worker, release_project_activity_lease,
)
from pre_simulation.pathway_builder.profile_chat.headless.models import ProfileChatWorkerIdentity
from pre_simulation.pathway_builder.profile_chat.headless.api import (
    _clean_descriptor, _clean_embedding_settings, _assert_credential_free,
    read_active_profile_chat_attempt, read_profile_chat_run_view,
)
from pre_simulation.shared.contracts.profile_variable_contract import project_profile_values
from .store import SurveyStore, TERMINAL, WORKER_MODULE, ACTIVITY_KIND, safe_id, now
from .questions import validate_questions
from .json_io import read_json_object
from .contracts import PROMPT_VERSION, LEGACY_PROMPT_VERSION
from .store import IDLE
from .harness import HARNESS_VERSION
from .harness.profile_only import MODES, PATHWAY, check_request, design as make_respondent_design, respondent_sources
from .deletion import (SurveyDeleted, ensure_visible, marker_path, delete_survey,
                       survey_deletion_status, resume_survey_deletions)


def survey_root(project_store, project_id):
    return project_store.builder_paths(project_id, "pathway_builder").builder_dir / "surveys"


def get_store(project_store, project_id, sim_id):
    return SurveyStore(ensure_visible(survey_root(project_store, project_id), sim_id))


def _project_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    return FileLock(str(root / "active.lock"), timeout=30)


def active_survey(project_store, project_id):
    root = survey_root(project_store, project_id)
    try:
        sim_id = read_json_object(root / "active.json")["sim_id"]
        return None if marker_path(root, sim_id).exists() else sim_id
    except FileNotFoundError:
        return None


def _release(project_store, project_id, state):
    release_project_activity_lease(project_store.project_dir(project_id), kind=ACTIVITY_KIND,
                                   operation_id=state["sim_id"], attempt_id=state["attempt_id"])


def reconcile_survey(project_store, project_id, sim_id):
    store = get_store(project_store, project_id, sim_id)
    state = store.state()
    if state["status"] in IDLE:
        # Repair the secondary lease-facing terminal record after a crash.
        with store.lock():
            state = store.state()
            if state["status"] in IDLE:
                attempt_state_path = store.attempt_dir() / "state.json"
                if not attempt_state_path.exists() or read_json_object(attempt_state_path) != state:
                    atomic_write_json(attempt_state_path, state)
                _release(project_store, project_id, state)
        return state
    identity = state.get("worker_identity")
    if identity is None:
        return state  # Unknown ownership is never inferred dead from heartbeat age.
    health = worker_liveness(ProfileChatWorkerIdentity.from_dict(identity),
                             expected_module=WORKER_MODULE, run_dir=store.attempt_dir())
    if health.status == "dead":
        with store.lock():
            current = store.state()
            if current["attempt_id"] != state["attempt_id"] or current["status"] in IDLE:
                return current
            state = store.update(state["attempt_id"], status="failed", phase="stopped",
                                 error="The survey worker stopped. Retry to resume saved answers.")
            _release(project_store, project_id, state)
    return state


def read_survey_view(project_store, project_id, sim_id):
    reconcile_survey(project_store, project_id, sim_id)
    return get_store(project_store, project_id, sim_id).view()


def survey_reader(project_store, project_id, sim_id):
    from .reader import SurveyReader
    return SurveyReader(get_store(project_store, project_id, sim_id).directory)


def _reader(project_store, project_id, sim_id, reader):
    expected = get_store(project_store, project_id, sim_id).directory
    if reader is not None and reader.store.directory != expected:
        raise ValueError("Survey reader belongs to another selection")
    return reader or survey_reader(project_store, project_id, sim_id)


def read_survey_metadata(project_store, project_id, sim_id, *, reader=None):
    return _reader(project_store, project_id, sim_id, reader).metadata()


def read_survey_progress(project_store, project_id, sim_id, *, reader=None):
    reconcile_survey(project_store, project_id, sim_id)
    return _reader(project_store, project_id, sim_id, reader).progress()


def read_survey_answer(project_store, project_id, sim_id, agent_id, question_id, *, reader=None, progress=None):
    return _reader(project_store, project_id, sim_id, reader).answer(agent_id, question_id, progress)


def read_survey_question_results(project_store, project_id, sim_id, question_id, *, reader=None):
    return _reader(project_store, project_id, sim_id, reader).question_results(question_id)


def list_surveys(project_store, project_id, completed_run_id=None):
    root = survey_root(project_store, project_id) / "runs"
    rows = []
    for path in root.glob("sim_*/state.json"):
        if marker_path(root.parent, path.parent.name).exists():
            continue
        try:
            state = read_json_object(path)
        except FileNotFoundError:
            continue  # Another session just removed this survey.
        if completed_run_id is None or state["completed_run_id"] == completed_run_id:
            rows.append(state)
    return sorted(rows, key=lambda item: item["created_at"], reverse=True)


def _assert_idle(project_store, project_id):
    active = active_survey(project_store, project_id)
    if active and reconcile_survey(project_store, project_id, active)["status"] not in IDLE:
        raise RuntimeError("A survey is already active in this project.")
    legacy = read_active_profile_chat_attempt(project_store, project_id)
    if legacy:
        view = read_profile_chat_run_view(project_store, project_id, legacy[1], legacy[2])
        if not view.state.is_terminal:
            raise RuntimeError("Wait for the existing profile-chat attempt to finish or cancel it first.")


def _launch(project_store, project_id, store, *, retries_attempt_id=None, target_agent_ids=None, retry_identity=None):
    previous = store.state()
    aid, instance = "attempt_" + uuid4().hex, str(uuid4())
    state = {**previous, "attempt_id": aid, "worker_instance_id": instance,
             "worker_identity": None, "launch_failed": False, "status": "queued", "phase": "planning" if not store.plan() else "answering",
             "error": None, "progress": {}, "revision": previous["revision"] + 1,
             "updated_at": now(), "retries_attempt_id": retries_attempt_id,
             "target_agent_ids": target_agent_ids, "retry_commands": {}, "retry_identity": retry_identity}
    attempt_dir = store.directory / "attempts" / aid
    payload = {"sim_id": state["sim_id"], "operation_id": state["sim_id"],
               "attempt_id": aid, "worker_instance_id": instance,
               "survey_dir": str(store.directory), "project_dir": str(project_store.project_dir(project_id)),
               "target_agent_ids": target_agent_ids}
    if store.input().get("harness_version"):
        state["harness_version"] = payload["harness_version"] = store.input()["harness_version"]
    with store.lock():
        atomic_write_json(attempt_dir / "input.json", payload)
        atomic_write_json(attempt_dir / "state.json", state)
        atomic_write_json(store.directory / "state.json", state)
    try:
        create_project_activity_lease(project_store.project_dir(project_id), kind=ACTIVITY_KIND,
            project_id=project_id, operation_id=state["sim_id"], attempt_id=aid,
            worker_instance_id=instance, expected_module=WORKER_MODULE, run_dir=attempt_dir, created_at=now())
        atomic_write_json(survey_root(project_store, project_id) / "active.json", {"sim_id": state["sim_id"]})
        process = launch_detached_worker(module=WORKER_MODULE, run_dir=attempt_dir,
                                        cwd=Path(__file__).resolve().parents[3], log_path=attempt_dir / "worker.log")
    except Exception:
        state = store.update(aid, status="failed", phase="stopped", launch_failed=True,
                             error="Could not start the survey worker. Retry the run.")
        _release(project_store, project_id, state)
        raise
    try:
        identity = ProfileChatWorkerIdentity(aid, instance, process.pid,
                     float(psutil.Process(process.pid).create_time()), current_host_boot_time())
        store.update(aid, worker_identity=identity.to_dict())
        if store.state()["status"] not in IDLE:
            attach_project_activity_worker(project_store.project_dir(project_id), kind=ACTIVITY_KIND,
                operation_id=state["sim_id"], attempt_id=aid, identity=identity.to_dict(), updated_at=now())
    except (psutil.Error, OSError, RuntimeError):
        pass  # The worker also attaches its own verified identity before execution.
    return aid


def start_survey(project_store, *, project_id, completed_run_id, survey, agent_ids, load_profile,
                 agent_count=15, concurrency=15, planner_descriptor, decomposition_descriptor,
                 chat_descriptor, embedding_settings, submission_id=None, respondent_design=PATHWAY, _require_review=True):
    design = make_respondent_design(respondent_design, agent_count)
    if design and not _require_review:
        raise ValueError("Profile-only respondents need the reviewed native survey harness.")
    if type(agent_count) is not int or agent_count < 1 or type(concurrency) is not int or concurrency < 1:
        raise ValueError("Agent count and concurrency must be positive integers.")
    available = list(dict.fromkeys(str(aid) for aid in agent_ids))
    if agent_count > len(available):
        raise ValueError(f"Requested {agent_count} agents, but only {len(available)} are available. Select fewer agents.")
    from .json_io import parse_json
    survey = copy.deepcopy(parse_json(survey, label="Survey input"))
    if _require_review:
        from .entry import mark_entry, normalize_entry
        mark_entry(survey)
        from .contracts import SURVEY_INPUT_SCHEMA, validate_schema
        validate_schema(survey, SURVEY_INPUT_SCHEMA, "survey input")
    if _require_review and survey.get("questions") is None and str(survey.get("text") or "").strip():
        from .questions import _typed_text
        survey["questions"], survey["question_contexts"] = _typed_text(survey["text"], survey.get("instructions", ""))
        mark_entry(survey)
    if survey.get("questions") is not None:
        entry = _require_review and bool(survey.get("entry_contract_version"))
        validated = (normalize_entry(survey["questions"], survey.get("instructions", ""), survey.get("question_contexts", {}))
                     if entry else validate_questions(survey["questions"], strict=_require_review))
        if _require_review:
            if not entry:
                survey["questions"] = validated
            unknown_contexts = set(survey.get("question_contexts", {})) - {q["question_id"] for q in validated}
            if unknown_contexts:
                raise ValueError("Survey context references unknown question IDs.")
    elif not str(survey.get("text") or "").strip():
        raise ValueError("Enter a survey or attach a question file.")
    root = survey_root(project_store, project_id)
    submission_id = safe_id(submission_id or uuid4().hex)
    with _project_lock(root):
        command = root / "submissions" / f"{submission_id}.json"
        if command.exists():
            previous = read_json_object(command)
            if previous.get("deleted") or marker_path(root, previous["sim_id"]).exists():
                raise SurveyDeleted("This submission was deleted. Prepare a new survey to run it again.")
            return previous["sim_id"]
        _assert_idle(project_store, project_id)
        chosen = random.SystemRandom().sample(available, agent_count) if agent_count < len(available) else available
        agents = []
        for agent_id in chosen:
            loaded = load_profile(agent_id)
            variables = list(loaded["variable_names"])
            source = {"agent_id": agent_id, "profile": project_profile_values(loaded["profile"], variables),
                      "variable_names": variables, "pathways": copy.deepcopy(loaded["pathways"])}
            source["fingerprint"] = json_fingerprint(source)
            agents.extend(respondent_sources(source, MODES[respondent_design]))
        version = PROMPT_VERSION if _require_review else LEGACY_PROMPT_VERSION
        request = {"prompt_contract_version": version, "schema_version": "pathway_survey_input.v2" if _require_review else "pathway_survey_input.v1", "project_id": project_id,
                   "require_review": _require_review,
                   "completed_run_id": completed_run_id, "survey": survey, "agents": agents,
                   "concurrency": min(len(agents), concurrency), "requested_concurrency": concurrency,
                   "planner_descriptor": _clean_descriptor(planner_descriptor),
                   "decomposition_descriptor": _clean_descriptor(decomposition_descriptor),
                   "chat_descriptor": _clean_descriptor(chat_descriptor),
                   "embedding_settings": _clean_embedding_settings(embedding_settings)}
        # The private pre-review compatibility entrypoint retains its legacy contract.
        if _require_review:
            request["harness_version"] = HARNESS_VERSION
            from .storage_v2 import STORAGE_VERSION
            if HARNESS_VERSION:
                request["storage_format"] = STORAGE_VERSION
                from .harness.decomposition_v2 import VERSION
                request["decomposition_contract_version"] = VERSION
                from .harness.batch_decomposition import VERSION as BATCH_VERSION
                request["decomposition_batch_version"] = BATCH_VERSION
                from .harness.policy import EVIDENCE_VERSION, freeze_responder
                from pre_simulation.pathway_builder.llm.final_answer_boundary import POLICY as _BOUNDARY_POLICY
                request["evidence_context_version"] = EVIDENCE_VERSION
                request["responder_policy"] = freeze_responder(
                    boundary=(
                        chat_descriptor.get("request_kwargs", {}).get("final_answer_boundary")
                        == _BOUNDARY_POLICY
                    ),
                    # New surveys ask only for evidence_chain; steps are derived.
                    steps=False,
                )
        if design:
            if not request.get("evidence_context_version"):
                raise ValueError("Profile-only respondents require the native survey harness with evidence context v2.")
            request["respondent_design"] = design
            check_request(request)
        _assert_credential_free(request)
        sim_id = "sim_" + uuid4().hex
        store = SurveyStore(root / "runs" / sim_id)
        stamp = now()
        atomic_write_json(store.directory / "input.json", request)
        atomic_write_json(store.directory / "state.json", {
            "schema_version": "pathway_survey_state.v2" if _require_review else "pathway_survey_state.v1", "sim_id": sim_id, "operation_id": sim_id,
            "project_id": project_id, "completed_run_id": completed_run_id,
            "input_fingerprint": json_fingerprint(request), "status": "queued", "revision": 0,
            "created_at": stamp, "updated_at": stamp, "attempt_id": None,
            **({"respondent_mode": respondent_design} if design else {}),
        })
        atomic_write_json(command, {"sim_id": sim_id})
        _launch(project_store, project_id, store)
        return sim_id


def prepare_survey(project_store, **kwargs):
    """Freeze a native survey request, then stop for shared-plan review."""
    kwargs.pop("_require_review", None)
    return start_survey(project_store, **kwargs, _require_review=True)


def approve_survey(project_store, project_id, sim_id, plan_fingerprint):
    """Approve the exact durable plan once. Repeated approval never relaunches it."""
    with _project_lock(survey_root(project_store, project_id)):
        store = get_store(project_store, project_id, sim_id)
        state = reconcile_survey(project_store, project_id, sim_id)
        plan = store.plan()
        if not plan or not plan_fingerprint or json_fingerprint(plan) != plan_fingerprint:
            raise ValueError("The reviewed plan changed. Reload and review the current plan.")
        if not store.input().get("require_review"):
            raise RuntimeError("This legacy survey does not use plan approval.")
        if state.get("approved_plan_fingerprint") == plan_fingerprint:
            return state["attempt_id"]
        if state["status"] != "awaiting_review":
            raise RuntimeError("Only a survey awaiting review can be approved.")
        _assert_idle(project_store, project_id)
        store.update(state["attempt_id"], approved_plan_fingerprint=plan_fingerprint, approved_at=now())
        return _launch(project_store, project_id, store)


def cancel_survey(project_store, project_id, sim_id, attempt_id):
    store = get_store(project_store, project_id, sim_id)
    with store.lock():
        state = store.assert_owner(attempt_id)
        if state["status"] in TERMINAL:
            return
        if state["status"] == "awaiting_review":
            state = store.update(attempt_id, status="cancelled", phase="finished")
            _release(project_store, project_id, state)
            return
        path = store.attempt_dir(attempt_id) / "cancel.json"
        if not path.exists():
            atomic_write_json(path, {"attempt_id": attempt_id, "requested_at": now()})


def retry_survey(project_store, project_id, sim_id, attempt_id):
    with _project_lock(survey_root(project_store, project_id)):
        store = get_store(project_store, project_id, sim_id)
        state = reconcile_survey(project_store, project_id, sim_id)
        if state.get("retries_attempt_id") == attempt_id and state.get("target_agent_ids") is None:
            return state["attempt_id"]
        if state["attempt_id"] != attempt_id or state["status"] not in {"failed", "cancelled"}:
            raise RuntimeError("Only the current stopped survey attempt can be retried.")
        _assert_idle(project_store, project_id)
        return _launch(project_store, project_id, store, retries_attempt_id=attempt_id)


def retry_survey_agent(project_store, project_id, sim_id, attempt_id, agent_id, expected_revision):
    """Accept exactly one retry for a particular durable failure revision."""
    agent_id = str(agent_id)
    if type(expected_revision) is not int:
        raise ValueError("Retry requires an agent checkpoint revision")
    identity = json_fingerprint([sim_id, attempt_id, agent_id, expected_revision])
    with _project_lock(survey_root(project_store, project_id)):
        reconcile_survey(project_store, project_id, sim_id)
        store = get_store(project_store, project_id, sim_id)
        with store.lock():
            state = store.state()
            if state.get("retry_identity") == identity or identity in state.get("retry_commands", {}):
                return identity
            if state["attempt_id"] != attempt_id:
                raise RuntimeError("This retry belongs to an older survey attempt.")
            if agent_id not in {str(s["agent_id"]) for s in store.input(copy_result=False)["agents"]}:
                raise ValueError("Agent does not belong to this survey")
            record = store.checkpoint(agent_id)
            if (not record or record["revision"] != expected_revision
                    or (record["status"] != "failed" and not (state["status"] in {"failed", "cancelled"}
                        and record["status"] in {"running", "queued"}))):
                raise RuntimeError("Only the current failed agent can be retried.")
            if state["status"] not in IDLE:
                if store.cancelled(attempt_id):
                    raise RuntimeError("The survey is cancelling. Wait for it to stop.")
                commands = {**state.get("retry_commands", {}), identity: {
                    "agent_id": agent_id, "expected_revision": expected_revision,
                    "status": "accepted", "requested_at": now()}}
                store.update(attempt_id, retry_commands=commands)
                return identity
        if state["status"] not in {"failed", "cancelled"}:
            raise RuntimeError("This survey cannot be retried.")
        _assert_idle(project_store, project_id)
        _launch(project_store, project_id, store, retries_attempt_id=attempt_id,
                target_agent_ids=[agent_id], retry_identity=identity)
        return identity


def read_survey_response_previews(project_store, project_id, sim_id, attempt_id, agent_ids, include_planner=False):
    """Read only bounded preview files, without reconciliation or run locks."""
    from .response_preview import read_preview
    directory = survey_root(project_store, project_id) / "runs" / safe_id(sim_id) / "attempts" / safe_id(attempt_id)
    def read(aid):
        return read_preview(directory, project_id=project_id, sim_id=sim_id, attempt_id=attempt_id, agent_id=aid)
    return {"agents": {str(aid): read(str(aid)) for aid in agent_ids},
            "planner": read(None) if include_planner else None}
