from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from pre_simulation.pathway_builder.agents.chat_agent import ChatResult
from pre_simulation.pathway_builder.agents.planner_agent import (
    PlannerResult,
    PlannerTask,
    complete_runtime_task,
    create_runtime_master_plan,
    fail_runtime_task,
    mark_runtime_task_running,
)
from pre_simulation.pathway_builder.profile_chat import execution_runtime
from pre_simulation.pathway_builder.profile_chat.conversation_store import (
    ConversationConflictError,
    ProfileChatConversationStore,
)
from pre_simulation.pathway_builder.profile_chat.execution_runtime import (
    ProfileChatCancelled,
    ProfileChatExecutionDependencies,
    execute_current_plan_task,
    prepare_conversation_plan,
)
from pre_simulation.pathway_builder.profile_chat.headless import api
from pre_simulation.pathway_builder.profile_chat.headless.models import (
    ProfileChatRunRequest,
    ProfileChatRunState,
    ProfileChatWorkerIdentity,
)
from pre_simulation.pathway_builder.profile_chat.headless.run_store import (
    ProfileChatRunStore,
    utc_now_iso,
)
from pre_simulation.pathway_builder.profile_chat.headless.runner import (
    WorkerRuntime,
)
from pre_simulation.pathway_builder.profile_chat.headless import runner
from pre_simulation.pathway_builder.profile_chat.headless.process_manager import (
    current_host_boot_time,
    profile_chat_worker_liveness,
)
from pre_simulation.pathway_builder.profile_chat.models import (
    new_profile_chat_conversation,
)
from pre_simulation.shared.project_manager.activity_lease import (
    create_project_activity_lease,
)
from pre_simulation.shared.project_manager.models import (
    ArtifactInput,
    PreSimulationProjectError,
    PreSimulationProjectStore,
)
from pre_simulation.shared.worker_runtime.atomic_io import (
    atomic_write_json,
    json_fingerprint,
)


def _source() -> tuple[dict, list[str], list[dict], str]:
    profile = {"income": "stable"}
    variables = ["income"]
    pathways: list[dict] = []
    fingerprint = json_fingerprint(
        {
            "profile": profile,
            "variable_names": variables,
            "pathways": pathways,
        }
    )
    return profile, variables, pathways, fingerprint


def _descriptor(**extra) -> dict:
    return {
        "provider": "ollama",
        "model": "test-model",
        "timeout": 10,
        "request_kwargs": {},
        **extra,
    }


def _project(tmp_path: Path) -> tuple[PreSimulationProjectStore, str, Path]:
    project_store = PreSimulationProjectStore(tmp_path / "projects")
    project = project_store.ensure_default_project()
    builder_dir = project_store.builder_paths(
        project.project_id, "pathway_builder"
    ).builder_dir
    return project_store, project.project_id, builder_dir


def _conversation_snapshot(
    tmp_path: Path,
) -> tuple[PreSimulationProjectStore, str, ProfileChatConversationStore, object]:
    project_store, project_id, builder_dir = _project(tmp_path)
    _profile, _variables, _pathways, source_fingerprint = _source()
    store = ProfileChatConversationStore(builder_dir)
    snapshot = store.create_conversation(
        project_id=project_id,
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint=source_fingerprint,
    )
    return project_store, project_id, store, snapshot


def _request(snapshot, project_id: str, **overrides) -> ProfileChatRunRequest:
    profile, variables, pathways, source_fingerprint = _source()
    body = {
        "project_id": project_id,
        "conversation_id": snapshot.conversation["conversation_id"],
        "completed_run_id": "run_1",
        "agent_id": "agent_1",
        "source_profile_fingerprint": source_fingerprint,
        "conversation_snapshot": snapshot.conversation,
        "source_conversation_fingerprint": snapshot.source_fingerprint,
        "frozen_profile": profile,
        "variable_names": variables,
        "pathways": pathways,
        "prompt": "What should this agent do?",
        "memory_enabled": True,
        "planner_descriptor": _descriptor(),
        "decomposition_descriptor": _descriptor(),
        "chat_descriptor": _descriptor(),
        "embedding_settings": {
            "embedding_provider": "local",
            "model_name": "test-encoder",
            "device": "cpu",
            "top_k": 15,
        },
        "mode": "turn",
    }
    body.update(overrides)
    return ProfileChatRunRequest.from_dict(body)


def test_conversations_are_durable_selectable_and_scope_isolated(
    tmp_path: Path,
) -> None:
    project_store, project_id, builder_dir = _project(tmp_path)
    _profile, _variables, _pathways, source_fingerprint = _source()
    store = ProfileChatConversationStore(builder_dir)
    first = store.create_conversation(
        project_id=project_id,
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint=source_fingerprint,
    )
    candidate = copy.deepcopy(first.conversation)
    candidate["messages"].append({"role": "user", "content": "First question"})
    first = store.publish(
        candidate, expected_source_fingerprint=first.source_fingerprint
    )
    second = store.create_conversation(
        project_id=project_id,
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint=source_fingerprint,
    )

    summaries, errors = store.list_conversations(
        project_id=project_id,
        completed_run_id="run_1",
        agent_id="agent_1",
    )
    assert not errors
    assert {item["conversation_id"] for item in summaries} == {
        first.conversation["conversation_id"],
        second.conversation["conversation_id"],
    }
    assert store.active_conversation_id(project_id, "run_1", "agent_1") == (
        second.conversation["conversation_id"]
    )
    store.select_conversation(
        first.conversation["conversation_id"],
        project_id=project_id,
        completed_run_id="run_1",
        agent_id="agent_1",
    )
    assert store.active_conversation_id(project_id, "run_1", "agent_1") == (
        first.conversation["conversation_id"]
    )
    other = store.create_conversation(
        project_id=project_id,
        completed_run_id="run_2",
        agent_id="agent_1",
        source_profile_fingerprint=source_fingerprint,
    )
    with pytest.raises(RuntimeError):
        store.select_conversation(
            other.conversation["conversation_id"],
            project_id=project_id,
            completed_run_id="run_1",
            agent_id="agent_1",
        )
    assert project_store.load_project(project_id).execution_lock is None


def test_conversation_publication_is_revisioned_compare_and_swap(
    tmp_path: Path,
) -> None:
    _project_store, _project_id, store, snapshot = _conversation_snapshot(tmp_path)
    first_candidate = copy.deepcopy(snapshot.conversation)
    first_candidate["messages"].append({"role": "user", "content": "A"})
    published = store.publish(
        first_candidate, expected_source_fingerprint=snapshot.source_fingerprint
    )
    assert published.conversation["revision"] == 1
    stale_candidate = copy.deepcopy(snapshot.conversation)
    stale_candidate["messages"].append({"role": "user", "content": "B"})
    with pytest.raises(ConversationConflictError):
        store.publish(
            stale_candidate,
            expected_source_fingerprint=snapshot.source_fingerprint,
        )
    assert store.load_snapshot(snapshot.conversation["conversation_id"]).conversation[
        "messages"
    ] == [{"role": "user", "content": "A"}]


class _RecordingClient:
    structured_output_mode = "prompt_json"

    def __init__(self, responses: list[str], calls: list[dict]) -> None:
        self.responses = list(responses)
        self.calls = calls

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": str(prompt), **kwargs})
        return self.responses.pop(0)


def _dependencies(
    *,
    planner_client,
    chat_client=None,
    decomposition_client=None,
    should_cancel=lambda: False,
) -> ProfileChatExecutionDependencies:
    descriptor = {"provider": "test", "model": "test", "request_kwargs": {}}
    return ProfileChatExecutionDependencies(
        planner_client=planner_client,
        decomposition_client=decomposition_client or object(),
        chat_client=chat_client or object(),
        planner_descriptor=descriptor,
        decomposition_descriptor=descriptor,
        chat_descriptor=descriptor,
        rag_registry=object(),
        rag_settings=object(),
        should_cancel=should_cancel,
    )


def test_planning_trace_matches_prompt_order_and_failure_is_non_mutating() -> None:
    conversation = new_profile_chat_conversation(
        project_id="1",
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint="source",
    )
    calls: list[dict] = []
    planner = _RecordingClient(
        [
            json.dumps(
                {
                    "plan_title": "Two checks",
                    "tasks": [
                        {
                            "task_id": "T1",
                            "kind": "question",
                            "title": "First",
                            "instruction": "Answer first",
                            "depends_on": [],
                        },
                        {
                            "task_id": "T2",
                            "kind": "question",
                            "title": "Second",
                            "instruction": "Answer second",
                            "depends_on": [],
                        },
                    ],
                }
            )
        ],
        calls,
    )
    planned = prepare_conversation_plan(
        conversation,
        prompt="Answer both",
        memory_enabled=False,
        dependencies=_dependencies(planner_client=planner),
    )
    assert [item["task_id"] for item in planned["active_plan"]["tasks"]] == [
        "T1",
        "T2",
    ]
    assert len(calls) == 1
    assert "Answer both" in calls[0]["prompt"]
    assert conversation["active_plan"] is None

    failing_calls: list[dict] = []
    failing = _RecordingClient(["invalid", "still invalid"], failing_calls)
    with pytest.raises(Exception):
        prepare_conversation_plan(
            conversation,
            prompt="Cannot plan",
            memory_enabled=False,
            dependencies=_dependencies(planner_client=failing),
        )
    assert conversation["active_plan"] is None
    assert conversation["messages"] == []
    assert len(failing_calls) == 2


def test_cancellation_after_provider_return_discards_uncommitted_planner_result() -> None:
    conversation = new_profile_chat_conversation(
        project_id="1",
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint="source",
    )
    cancelled = {"value": False}

    class CancellingClient(_RecordingClient):
        def generate(self, prompt, **kwargs):
            result = super().generate(prompt, **kwargs)
            cancelled["value"] = True
            return result

    client = CancellingClient(
        [
            json.dumps(
                {
                    "plan_title": "One",
                    "tasks": [
                        {
                            "task_id": "T1",
                            "kind": "task",
                            "title": "One",
                            "instruction": "Do one",
                            "depends_on": [],
                        }
                    ],
                }
            )
        ],
        [],
    )
    with pytest.raises(ProfileChatCancelled):
        prepare_conversation_plan(
            conversation,
            prompt="Do one",
            memory_enabled=False,
            dependencies=_dependencies(
                planner_client=client,
                should_cancel=lambda: cancelled["value"],
            ),
        )
    assert conversation["active_plan"] is None
    assert conversation["messages"] == []


class _Retrieval:
    enumerated_pathways: list[dict] = []
    profile_facts: list[dict] = []

    @staticmethod
    def diagnostics() -> dict:
        return {
            "queries": [{"query_id": "Q1", "question": "Second?"}],
            "hits": [],
            "retrieved_pathways": [],
        }


class _Decomposition:
    calls: list[dict] = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def decompose_and_retrieve(self, **kwargs):
        self.calls.append(kwargs)
        return _Retrieval()


def test_retry_runs_only_failed_current_task_and_preserves_committed_task(
    monkeypatch,
) -> None:
    plan = create_runtime_master_plan(
        PlannerResult(
            plan_title="Two",
            tasks=[
                PlannerTask("T1", "question", "First", "Answer first"),
                PlannerTask("T2", "question", "Second", "Answer second"),
            ],
        ),
        original_request="Answer both",
        memory_enabled=False,
    )
    mark_runtime_task_running(plan)
    complete_runtime_task(
        plan,
        task_id="T1",
        result={"response": "First committed"},
        interaction_id="q1",
    )
    mark_runtime_task_running(plan)
    fail_runtime_task(plan, "provider failed")
    first_snapshot = copy.deepcopy(plan["tasks"][0])
    conversation = new_profile_chat_conversation(
        project_id="1",
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint="source",
    )
    conversation["active_plan"] = plan
    conversation["next_interaction_seq"] = 2
    conversation["interaction_nodes"] = [
        {"interaction_id": "q1", "response_text": "First committed"}
    ]
    _Decomposition.calls = []
    monkeypatch.setattr(execution_runtime, "ChatRAG", lambda *_args: object())
    monkeypatch.setattr(execution_runtime, "DecompositionAgent", _Decomposition)
    monkeypatch.setattr(
        execution_runtime,
        "chat_agent_detailed",
        lambda *_args, **_kwargs: ChatResult(
            response="Second committed",
            conclusion="Second committed",
            valid=True,
        ),
    )
    outcome = execute_current_plan_task(
        conversation,
        frozen_profile={"income": "stable"},
        variable_names=["income"],
        pathways=[],
        run_identity="run",
        agent_id="agent_1",
        dependencies=_dependencies(planner_client=object()),
    )
    assert outcome["active_plan"]["tasks"][0] == first_snapshot
    assert outcome["active_plan"]["tasks"][1]["status"] == "completed"
    assert [item["interaction_id"] for item in outcome["interaction_nodes"]] == [
        "q1",
        "q2",
    ]
    assert len(_Decomposition.calls) == 1
    assert "Answer second" in _Decomposition.calls[0]["task"]


def test_run_store_input_commands_and_truncated_progress_are_durable(
    tmp_path: Path,
) -> None:
    _project_store, project_id, _conversation_store, snapshot = (
        _conversation_snapshot(tmp_path)
    )
    request = _request(snapshot, project_id)
    store = ProfileChatRunStore(tmp_path / "attempt")
    input_fingerprint = store.create_input(
        {
            "schema_version": "pathway_profile_chat_worker_input.v1",
            "operation_id": "operation_1",
            "attempt_id": "attempt_1",
            "worker_instance_id": "worker_1",
            "request": request.to_dict(),
        }
    )
    now = utc_now_iso()
    store.create_state(
        ProfileChatRunState(
            conversation_id=request.conversation_id,
            operation_id="operation_1",
            attempt_id="attempt_1",
            project_id=project_id,
            worker_instance_id="worker_1",
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            current_task=None,
            committed_sequence=0,
            checkpoint_fingerprint=request.source_conversation_fingerprint,
            created_at=now,
            updated_at=now,
        )
    )
    store.update_state(status="starting", phase="starting")
    store.record_progress(
        "started", state_changes={"status": "running", "phase": "planning"}
    )
    with store.progress_path.open("ab") as handle:
        handle.write(b'{"sequence":2')
    assert [item["sequence"] for item in store.read_progress()] == [1]
    assert store.request_cancel(attempt_id="attempt_1")
    assert store.request_cancel(attempt_id="attempt_1")
    command = json.loads(store.cancel_path.read_text(encoding="utf-8"))
    assert command["attempt_id"] == "attempt_1"
    assert store.read_input(expected_fingerprint=input_fingerprint)[
        "request"
    ] == request.to_dict()


def test_start_strips_ui_key_status_and_does_not_take_builder_lock(
    tmp_path: Path,
) -> None:
    project_store, project_id, _store, snapshot = _conversation_snapshot(tmp_path)
    request = _request(
        snapshot,
        project_id,
        planner_descriptor=_descriptor(api_key_status="available"),
    )
    with mock.patch.object(
        api,
        "launch_profile_chat_worker",
        return_value=SimpleNamespace(pid=os.getpid()),
    ):
        operation_id, attempt_id = api.start_profile_chat_turn(
            project_store, request
        )
    run_store = ProfileChatRunStore(
        api._run_dir(project_store, project_id, operation_id, attempt_id)
    )
    frozen_text = run_store.input_path.read_text(encoding="utf-8").lower()
    assert "api_key_status" not in frozen_text
    assert "apikey" not in frozen_text
    assert project_store.load_project(project_id).execution_lock is None


def _recovery_attempt(
    tmp_path: Path,
) -> tuple[
    PreSimulationProjectStore,
    str,
    ProfileChatConversationStore,
    object,
    ProfileChatRunStore,
]:
    project_store, project_id, conversation_store, snapshot = (
        _conversation_snapshot(tmp_path)
    )
    operation_id = "operation_1"
    attempt_id = "attempt_1"
    request = _request(snapshot, project_id)
    run_store = ProfileChatRunStore(
        api._run_dir(project_store, project_id, operation_id, attempt_id)
    )
    input_fingerprint = run_store.create_input(
        {
            "schema_version": "pathway_profile_chat_worker_input.v1",
            "project_id": project_id,
            "conversation_id": request.conversation_id,
            "operation_id": operation_id,
            "attempt_id": attempt_id,
            "worker_instance_id": "worker_1",
            "request": request.to_dict(),
        }
    )
    now = utc_now_iso()
    identity = ProfileChatWorkerIdentity(
        attempt_id=attempt_id,
        worker_instance_id="worker_1",
        pid=999_999,
        process_create_time=1.0,
        host_boot_time=1.0,
    )
    run_store.create_state(
        ProfileChatRunState(
            conversation_id=request.conversation_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
            project_id=project_id,
            worker_instance_id="worker_1",
            input_fingerprint=input_fingerprint,
            revision=0,
            status="running",
            phase="answering",
            current_task=None,
            committed_sequence=0,
            checkpoint_fingerprint=snapshot.source_fingerprint,
            created_at=now,
            updated_at=now,
            worker_identity=identity,
        )
    )
    return project_store, project_id, conversation_store, snapshot, run_store


def test_reconcile_adopts_final_candidate_published_before_worker_death(
    tmp_path: Path,
) -> None:
    project_store, project_id, conversation_store, snapshot, run_store = (
        _recovery_attempt(tmp_path)
    )
    candidate = copy.deepcopy(snapshot.conversation)
    candidate["messages"].extend(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
    )
    run_store.write_candidate(
        {
            "schema_version": "pathway_profile_chat_candidate_conversation.v1",
            "project_id": project_id,
            "conversation_id": snapshot.conversation["conversation_id"],
            "operation_id": "operation_1",
            "attempt_id": "attempt_1",
            "expected_source_fingerprint": snapshot.source_fingerprint,
            "conversation": candidate,
            "outcome_status": "completed",
        }
    )
    published = conversation_store.publish(
        candidate, expected_source_fingerprint=snapshot.source_fingerprint
    )
    dead = SimpleNamespace(status="dead", reason="process_missing")
    with mock.patch.object(
        api, "profile_chat_worker_liveness", return_value=dead
    ):
        state = api.reconcile_profile_chat_attempt(
            project_store,
            project_id,
            "operation_1",
            "attempt_1",
        )
    assert state.status == "completed"
    assert state.checkpoint_fingerprint == published.source_fingerprint
    result = json.loads(run_store.result_path.read_text(encoding="utf-8"))
    assert result["status"] == "completed"


def test_reconcile_fails_closed_on_conversation_cas_conflict(
    tmp_path: Path,
) -> None:
    project_store, project_id, conversation_store, snapshot, run_store = (
        _recovery_attempt(tmp_path)
    )
    changed = copy.deepcopy(snapshot.conversation)
    changed["messages"].append({"role": "user", "content": "External change"})
    current = conversation_store.publish(
        changed, expected_source_fingerprint=snapshot.source_fingerprint
    )
    dead = SimpleNamespace(status="dead", reason="process_missing")
    with mock.patch.object(
        api, "profile_chat_worker_liveness", return_value=dead
    ):
        state = api.reconcile_profile_chat_attempt(
            project_store,
            project_id,
            "operation_1",
            "attempt_1",
        )
    assert state.status == "failed"
    assert not state.resumable
    assert state.error["type"] == "conversation_conflict"
    assert state.checkpoint_fingerprint == snapshot.source_fingerprint
    assert conversation_store.load_snapshot(
        snapshot.conversation["conversation_id"]
    ).source_fingerprint == current.source_fingerprint


def test_live_or_unknown_liveness_never_fails_or_releases_attempt(
    tmp_path: Path,
) -> None:
    project_store, project_id, _store, _snapshot, run_store = _recovery_attempt(
        tmp_path
    )
    for status, reason in (
        ("alive", "verified"),
        ("unknown", "AccessDenied"),
    ):
        with mock.patch.object(
            api,
            "profile_chat_worker_liveness",
            return_value=SimpleNamespace(status=status, reason=reason),
        ):
            state = api.reconcile_profile_chat_attempt(
                project_store,
                project_id,
                "operation_1",
                "attempt_1",
            )
        assert state.status == "running"
        assert not run_store.result_path.exists()


def test_project_activity_lease_blocks_only_trash_until_terminal(
    tmp_path: Path,
) -> None:
    project_store = PreSimulationProjectStore(tmp_path / "projects")
    project_store.ensure_default_project()
    project = project_store.create_project("Chat project")
    run_dir = tmp_path / "chat-attempt"
    run_dir.mkdir(parents=True)
    create_project_activity_lease(
        project_store.project_dir(project.project_id),
        kind="profile_chat",
        project_id=project.project_id,
        operation_id="operation_1",
        attempt_id="attempt_1",
        worker_instance_id="worker_1",
        expected_module="profile.chat.worker",
        run_dir=run_dir,
        created_at=utc_now_iso(),
    )
    renamed = project_store.rename_project(project.project_id, "Renamed")
    assert renamed.name == "Renamed"
    token = project_store.acquire_execution(
        project.project_id, "profile_builder", owner="streamlit"
    )
    project_store.release_execution(
        project.project_id,
        token,
        status="cancelled",
        phase="cancelled",
    )
    with pytest.raises(PreSimulationProjectError, match="independent activity"):
        project_store.trash_project(project.project_id)
    atomic_write_json(
        run_dir / "state.json",
        {
            "operation_id": "operation_1",
            "attempt_id": "attempt_1",
            "status": "completed",
        },
    )
    project_store.trash_project(project.project_id)
    assert project_store.load_project(project.project_id, trashed=True).trashed


def _failed_plan_conversation(snapshot) -> dict:
    plan = create_runtime_master_plan(
        PlannerResult(
            plan_title="Retry",
            tasks=[PlannerTask("T1", "question", "Only", "Answer only")],
        ),
        original_request="Answer only",
        memory_enabled=False,
    )
    mark_runtime_task_running(plan)
    fail_runtime_task(plan, "provider failed")
    conversation = copy.deepcopy(snapshot.conversation)
    conversation["active_plan"] = plan
    return conversation


def _worker_attempt(
    tmp_path: Path,
    *,
    mode: str,
) -> tuple[
    PreSimulationProjectStore,
    ProfileChatConversationStore,
    ProfileChatRunStore,
    dict,
]:
    project_store, project_id, conversation_store, snapshot = (
        _conversation_snapshot(tmp_path)
    )
    failed = _failed_plan_conversation(snapshot)
    snapshot = conversation_store.publish(
        failed, expected_source_fingerprint=snapshot.source_fingerprint
    )
    request = _request(
        snapshot,
        project_id,
        prompt="Answer only",
        memory_enabled=False,
        mode=mode,
    )
    operation_id = "operation_worker"
    attempt_id = "attempt_worker"
    run_store = ProfileChatRunStore(
        api._run_dir(project_store, project_id, operation_id, attempt_id)
    )
    envelope = {
        "schema_version": "pathway_profile_chat_worker_input.v1",
        "project_id": project_id,
        "conversation_id": request.conversation_id,
        "operation_id": operation_id,
        "attempt_id": attempt_id,
        "worker_instance_id": "worker_instance",
        "retries_attempt_id": "attempt_prior",
        "created_at": utc_now_iso(),
        "pathway_builder_dir": str(
            project_store.builder_paths(
                project_id, "pathway_builder"
            ).builder_dir
        ),
        "project_dir": str(project_store.project_dir(project_id)),
        "request": request.to_dict(),
    }
    input_fingerprint = run_store.create_input(envelope)
    now = utc_now_iso()
    run_store.create_state(
        ProfileChatRunState(
            conversation_id=request.conversation_id,
            operation_id=operation_id,
            attempt_id=attempt_id,
            project_id=project_id,
            worker_instance_id="worker_instance",
            input_fingerprint=input_fingerprint,
            revision=0,
            status="queued",
            phase="launching",
            current_task=None,
            committed_sequence=0,
            checkpoint_fingerprint=snapshot.source_fingerprint,
            created_at=now,
            updated_at=now,
            retries_attempt_id="attempt_prior",
        )
    )
    create_project_activity_lease(
        project_store.project_dir(project_id),
        kind="profile_chat",
        project_id=project_id,
        operation_id=operation_id,
        attempt_id=attempt_id,
        worker_instance_id="worker_instance",
        expected_module=api.WORKER_MODULE,
        run_dir=run_store.run_dir,
        created_at=now,
    )
    return project_store, conversation_store, run_store, envelope


def test_retry_worker_skips_planner_and_commits_one_final_exchange(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project_store, conversation_store, run_store, envelope = _worker_attempt(
        tmp_path, mode="retry"
    )
    calls = {"planner": 0, "task": 0}

    def no_planner(*_args, **_kwargs):
        calls["planner"] += 1
        raise AssertionError("planner must not replay after a plan checkpoint")

    def finish_task(conversation, **_kwargs):
        calls["task"] += 1
        working = copy.deepcopy(conversation)
        plan = working["active_plan"]
        from pre_simulation.pathway_builder.agents.planner_agent import (
            retry_runtime_task,
        )

        retry_runtime_task(plan)
        mark_runtime_task_running(plan)
        complete_runtime_task(
            plan,
            task_id="T1",
            result={
                "response": "Committed answer",
                "activated_pathway_ids": [],
                "used_profile_fact_ids": [],
            },
            interaction_id="q1",
        )
        working["interaction_nodes"].append(
            {"interaction_id": "q1", "response_text": "Committed answer"}
        )
        working["next_interaction_seq"] = 2
        return working

    monkeypatch.setattr(runner, "prepare_conversation_plan", no_planner)
    monkeypatch.setattr(runner, "execute_current_plan_task", finish_task)
    monkeypatch.setattr(
        WorkerRuntime, "_build_dependencies", lambda self: object()
    )
    WorkerRuntime(run_store, envelope).run()
    state = run_store.read_state()
    final = conversation_store.load_snapshot(state.conversation_id).conversation
    assert state.status == "completed"
    assert calls == {"planner": 0, "task": 1}
    assert [message["role"] for message in final["messages"]] == [
        "user",
        "assistant",
    ]
    assert final["active_plan"] is None


def test_failed_plan_cancellation_attempt_uses_no_llm(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project_store, conversation_store, run_store, envelope = _worker_attempt(
        tmp_path, mode="cancel_failed"
    )
    monkeypatch.setattr(
        runner,
        "_build_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cancel finalization must not initialize an LLM")
        ),
    )
    WorkerRuntime(run_store, envelope).run()
    state = run_store.read_state()
    final = conversation_store.load_snapshot(state.conversation_id).conversation
    assert state.status == "cancelled"
    assert final["active_plan"] is None
    assert final["messages"][-1]["plan_status"] == "cancelled"


def test_retry_command_is_idempotent_for_same_failed_attempt(
    tmp_path: Path,
) -> None:
    project_store, project_id, conversation_store, snapshot, prior_store = (
        _recovery_attempt(tmp_path)
    )
    failed = _failed_plan_conversation(snapshot)
    published = conversation_store.publish(
        failed, expected_source_fingerprint=snapshot.source_fingerprint
    )
    prior_store.update_state(
        status="failed",
        phase="failed",
        finished_at=utc_now_iso(),
        checkpoint_fingerprint=published.source_fingerprint,
        error={"type": "test", "message": "failed"},
        resumable=True,
    )
    api._write_active(
        project_store,
        project_id=project_id,
        conversation_id=published.conversation["conversation_id"],
        operation_id="operation_1",
        attempt_id="attempt_1",
    )
    with mock.patch.object(
        api,
        "launch_profile_chat_worker",
        return_value=SimpleNamespace(pid=os.getpid()),
    ):
        first = api.retry_profile_chat_turn(
            project_store, project_id, "operation_1", "attempt_1"
        )
        second = api.retry_profile_chat_turn(
            project_store, project_id, "operation_1", "attempt_1"
        )
    assert first == second


def test_worker_input_rejects_credentials_nested_in_request_kwargs(
    tmp_path: Path,
) -> None:
    project_store, project_id, _store, snapshot = _conversation_snapshot(tmp_path)
    request = _request(
        snapshot,
        project_id,
        planner_descriptor=_descriptor(
            request_kwargs={"authorization": "Bearer private"}
        ),
    )
    with pytest.raises(ValueError, match="cannot contain"):
        api.start_profile_chat_turn(project_store, request)


def test_chat_runtime_never_changes_pathway_publication_or_handoff_bytes(
    tmp_path: Path,
) -> None:
    project_store, project_id, builder_dir = _project(tmp_path)
    publication = project_store.publish(
        project_id,
        "pathway_builder",
        {
            "output.pathways_csv": ArtifactInput.text(
                "output/pathways.csv", "id,pathways\n1,[]\n", artifact_type="csv"
            ),
            "output.simulation_ready_csv": ArtifactInput.text(
                "output/simulation_ready.csv",
                "profile_id,profile\n1,test\n",
                artifact_type="csv",
            ),
            "output.bundle_json": ArtifactInput.json(
                "output/bundle.json", {"schema_version": "bundle.test"}
            ),
        },
        summary={"profile_count": 1},
    )
    protected = [
        builder_dir / reference["path"]
        for reference in publication.artifacts.values()
    ] + [builder_dir / "publication.json"]
    before = {path: path.read_bytes() for path in protected}
    _profile, _variables, _pathways, source_fingerprint = _source()
    conversation_store = ProfileChatConversationStore(builder_dir)
    snapshot = conversation_store.create_conversation(
        project_id=project_id,
        completed_run_id="run_1",
        agent_id="agent_1",
        source_profile_fingerprint=source_fingerprint,
    )
    candidate = copy.deepcopy(snapshot.conversation)
    candidate["messages"].append({"role": "user", "content": "Chat only"})
    conversation_store.publish(
        candidate, expected_source_fingerprint=snapshot.source_fingerprint
    )
    assert {path: path.read_bytes() for path in protected} == before
    assert (_builder_dir := builder_dir / "chatbot").is_dir()
    assert not any(
        "chatbot" in str(reference["path"])
        for reference in project_store.load_publication(
            project_id, "pathway_builder"
        ).artifacts.values()
    )


def test_profile_chat_liveness_rejects_boot_create_time_and_command_mismatch(
    tmp_path: Path, monkeypatch,
) -> None:
    process = __import__("psutil").Process(os.getpid())
    base = {
        "attempt_id": "attempt_1",
        "worker_instance_id": "worker_1",
        "pid": os.getpid(),
        "process_create_time": float(process.create_time()),
        "host_boot_time": current_host_boot_time(),
    }
    monkeypatch.setattr(__import__("psutil"), "boot_time", lambda: base["host_boot_time"])
    boot_mismatch = profile_chat_worker_liveness(
        ProfileChatWorkerIdentity(**{**base, "host_boot_time": 1.0}),
        run_dir=tmp_path,
    )
    assert boot_mismatch.reason == "host_boot_time_mismatch"
    create_mismatch = profile_chat_worker_liveness(
        ProfileChatWorkerIdentity(**{**base, "process_create_time": 1.0}),
        run_dir=tmp_path,
    )
    assert create_mismatch.reason == "process_creation_time_mismatch"
    command_mismatch = profile_chat_worker_liveness(
        ProfileChatWorkerIdentity(**base), run_dir=tmp_path
    )
    assert command_mismatch.reason == "worker_command_mismatch"
