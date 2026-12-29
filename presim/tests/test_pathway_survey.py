from __future__ import annotations

import asyncio
import copy
import csv
import io
import json
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest
from openpyxl import Workbook

from pre_simulation.pathway_builder.survey.legacy_questions import ingest_survey, validate_questions, plan_survey
from pre_simulation.pathway_builder.survey.answers import parse_survey_result, survey_output_tool
from pre_simulation.pathway_builder.survey import api
from pre_simulation.pathway_builder.survey.store import SurveyStore
from pre_simulation.pathway_builder.survey.runner import SurveyRuntime
from pre_simulation.pathway_builder.survey.results import question_results, export_csv, survey_rows
from pre_simulation.pathway_builder.survey.progress import reduce_progress, agent_progress_view
from pre_simulation.pathway_builder.agents import chat_agent as chat
from pre_simulation.pathway_builder.profile_chat import execution_runtime
from pre_simulation.pathway_builder.profile_chat.execution_runtime import ProfileChatExecutionDependencies
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object
from pre_simulation.shared.run_progress_panel import run_progress_view_html


def question(kind="single_choice", qid="Q1"):
    return validate_questions([{"question_id": qid, "question": "Which option?", "question_type": kind,
                                "options": [] if kind == "free_text" else ["First", "Second", "Third"]}])[0]


def answer(q=None, **overrides):
    q = q or question()
    result = {"question_id": q["question_id"], "answer_status": "answered",
        "selected_option_ids": [] if q["question_type"] == "free_text" else ["O1"],
        "answer_text": "My answer" if q["question_type"] == "free_text" else "",
        "evidence_chain": [], "reasoning_steps": [], "conclusion": "A conclusion",
        "response": "A grounded answer", "interaction_points": ["A grounded answer"], "context_interactions": []}
    return {**result, **overrides}


def parse(payload, q=None, **kwargs):
    return parse_survey_result(json.dumps(payload), q or question(), {1}, {"q1": ["Exact point"]}, {"V1"}, **kwargs)


def test_text_options_parent_context_and_explicit_multi():
    result = ingest_survey("1. Select all that apply: Which options fit?\na) Walking\nb) Cycling")
    q = result["questions"][0]
    assert q["question_id"] == "1"
    assert q["question_type"] == "multi_select"
    assert q["options"] == [{"id": "a", "label": "Walking"}, {"id": "b", "label": "Cycling"}]
    planned = plan_survey(result, None)
    assert planned["plan"]["attempts"] == 0
    assert "Preserve and use these answer choices" in planned["plan"]["tasks"][0]["instruction"]


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_tabular_ingestion(suffix):
    rows = [["question_id", "question", "question_type", "options"],
            ["travel", "How do you travel?", "multi_select", '["Walk", "Bus"]'],
            ["", "Why?", "", ""]]
    if suffix == "csv":
        stream = io.StringIO()
        csv.writer(stream).writerows(rows)
        content = stream.getvalue().encode()
    else:
        book = Workbook()
        for row in rows:
            book.active.append(row)
        book.create_sheet("ignored").append(["Not a survey"])
        stream = io.BytesIO()
        book.save(stream)
        content = stream.getvalue()
    source = ingest_survey("Imagine a wet day.", filename="survey." + suffix, content=content)
    assert source["instructions"] == "Imagine a wet day."
    assert source["questions"][0]["question_id"] == "travel"
    assert source["questions"][1]["question_id"] == "Q2"
    assert source["questions"][1]["question_type"] == "free_text"


@pytest.mark.parametrize("rows", [[], [{}], [{"question": "?", "options": "a,b"}],
    [{"question": "?", "options": ["A", "A"]}], [{"question": "?", "question_type": "multi_select"}],
    [{"question": "?", "question_type": "free_text", "options": ["A"]}],
    [{"question": "?", "question_id": "same"}] * 2,
    [{"question": "?"}] * 51])
def test_invalid_surveys(rows):
    with pytest.raises(ValueError):
        validate_questions(rows)


def test_fifty_questions_and_txt_instructions():
    rows = validate_questions([{"question": f"Question {i}?"} for i in range(50)])
    assert rows[-1]["question_id"] == "Q50"
    result = ingest_survey("Scenario", filename="survey.txt", content=b"1. Why?")
    assert result["instructions"] == "Scenario"


def test_invalid_workbook_and_non_array_options_are_actionable():
    with pytest.raises(ValueError, match="valid, unencrypted Excel workbook"):
        ingest_survey(filename="survey.xlsx", content=b"not an Excel workbook")
    with pytest.raises(ValueError, match="options must be an array"):
        validate_questions([{"question": "Why?", "options": 0}])


def test_shared_prose_planner_correction_and_profile_independence():
    class Client:
        def __init__(self):
            self.calls = []
        def generate(self, prompt, **kwargs):
            self.calls.append(prompt)
            return "{}" if len(self.calls) == 1 else json.dumps({"questions": [question("free_text")]})
    client = Client()
    result = plan_survey(ingest_survey("How do you feel today?"), client)
    assert len(client.calls) == result["plan"]["attempts"] == 2
    assert "Correct" in client.calls[1]
    assert result["questions"][0]["question_type"] == "free_text"


@pytest.mark.parametrize("overrides", [
    {"question_id": "wrong"}, {"extra": True}, {"selected_option_ids": ["O4"]},
    {"selected_option_ids": ["O1", "O1"]}, {"selected_option_ids": ["O1", "O2"]},
    {"selected_option_ids": []}, {"answer_text": "First"}, {"answer_status": "maybe"},
    {"evidence_chain": ["V99"]}, {"evidence_chain": ["V1", "V1"]},
    {"evidence_chain": ["V1"]}, {"response": ""},
    {"context_interactions": [{"interaction_id": "q1", "reused_points": ["Invented"]}]},
    {"context_interactions": [{"interaction_id": "unknown", "reused_points": ["Exact point"]}]},
])
def test_strict_answer_rejects_malformed_fields(overrides):
    with pytest.raises(chat.ChatValidationError):
        parse(answer(**overrides))


def test_multi_select_is_canonical_and_unable_is_explicit():
    q = question("multi_select")
    parsed = parse(answer(q, selected_option_ids=["O2", "O1"]), q)
    assert parsed.survey_answer["selected_option_ids"] == ["O1", "O2"]
    result = parse(answer(answer_status="unable_to_answer", selected_option_ids=[]))
    assert result.survey_answer["answer_status"] == "unable_to_answer"
    with pytest.raises(chat.ChatValidationError):
        parse(answer(answer_status="unable_to_answer"))


def test_strict_evidence_order_and_exact_reuse():
    payload = answer(evidence_chain=["V1", "P1"], reasoning_steps=[
        {"evidence_id": "V1", "stage": "framing", "contribution": "A"},
        {"evidence_id": "P1", "stage": "decision", "contribution": "B"}],
        context_interactions=[{"interaction_id": "q1", "reused_points": ["Exact point"]}])
    assert parse(payload).evidence_chain == ["V1", "P1"]
    payload["reasoning_steps"].reverse()
    with pytest.raises(chat.ChatValidationError):
        parse(payload)


@pytest.mark.parametrize("mode", ["prompt_json", "json_object", "forced_tool"])
def test_responder_corrects_once_and_preserves_provider_modes(mode):
    class Client:
        structured_output_mode = mode
        def __init__(self):
            self.calls = []
        def generate(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            return "{}" if len(self.calls) == 1 else json.dumps(answer())
    client = Client()
    result = chat.chat_agent_detailed([], "Question", [], [], client, survey_question=question())
    assert result.valid and len(client.calls) == 2
    options = client.calls[-1][1]["request_kwargs"]
    if mode == "forced_tool":
        assert options["tool_choice"]["function"]["name"] == "submit_survey_answer"
        assert "submit_pathway_chat" not in client.calls[-1][0]
    elif mode == "json_object":
        assert options["response_format"] == {"type": "json_object"}


DESCRIPTOR = {"provider": "ollama", "model": "test", "request_kwargs": {}, "timeout": 2}


def setup_run(tmp_path, monkeypatch, n=3, concurrency=2):
    project_store = PreSimulationProjectStore(tmp_path / "projects")
    project_id = project_store.ensure_default_project().project_id
    monkeypatch.setattr(api, "launch_detached_worker", lambda **kw: SimpleNamespace(pid=99999999))
    def load(aid):
        return {"profile": {"income": aid}, "variable_names": ["income"], "pathways": []}
    args = dict(project_id=project_id, completed_run_id="run_1", _require_review=False,
        survey={"questions": [question("free_text", f"Q{i}") for i in range(1, 4)], "text": "", "instructions": ""},
        agent_ids=[f"a{i}" for i in range(n)], load_profile=load,
        agent_count=n, concurrency=concurrency,
        planner_descriptor=DESCRIPTOR, decomposition_descriptor=DESCRIPTOR, chat_descriptor=DESCRIPTOR, embedding_settings={})
    sim_id = api.start_survey(project_store, **args)
    store = api.get_store(project_store, project_id, sim_id)
    payload = read_json_object(store.attempt_dir() / "input.json")
    return project_store, project_id, store, payload, args


class Harness:
    def __init__(self, monkeypatch, store, payload):
        self.store, self.payload = store, payload
        self.lock = threading.Lock()
        self.active = self.peak = 0
        self.calls, self.contexts = [], []
        self.fail = None
        self.cancel = False
        self.plan_calls = 0
        owner = self
        class Decomposition:
            def __init__(self, *args, **kwargs):
                pass
            def decompose_and_retrieve(self, **kwargs):
                owner.contexts.append((kwargs["agent_id"], kwargs["conversation_context"]))
                return SimpleNamespace(enumerated_pathways=[], profile_facts=[], diagnostics=lambda: {})
        monkeypatch.setattr(execution_runtime, "DecompositionAgent", Decomposition)
        monkeypatch.setattr(execution_runtime, "ChatRAG", lambda *args: object())

    def dependencies(self, aid, callback):
        owner = self
        class Client:
            def generate(self, prompt, **kwargs):
                q = (json.JSONDecoder().raw_decode(prompt)[0]["current_question"] if prompt.startswith("{")
                     else json.JSONDecoder().raw_decode(prompt.split("Survey question contract:\n")[1])[0])
                with owner.lock:
                    owner.active += 1
                    owner.peak = max(owner.peak, owner.active)
                    owner.calls.append((aid, q["question_id"]))
                time.sleep(0.015)
                with owner.lock:
                    owner.active -= 1
                if owner.cancel:
                    atomic_write_json(owner.store.attempt_dir() / "cancel.json", {"attempt_id": owner.store.state()["attempt_id"]})
                if owner.fail == (aid, q["question_id"]):
                    return "{}"
                response = f"{aid}:{q['question_id']}"
                return json.dumps(answer(q, answer_text=response, response=response, interaction_points=[response]))
        return ProfileChatExecutionDependencies(None, object(), Client(), {}, DESCRIPTOR, DESCRIPTOR,
            object(), object(), should_cancel=lambda: self.store.cancelled(self.store.state()["attempt_id"]),
            on_progress=callback, memory_token_limit=65000)

    def planner(self, *args):
        self.plan_calls += 1
        return plan_survey(*args)

    def run(self):
        payload = read_json_object(self.store.attempt_dir() / "input.json")
        asyncio.run(SurveyRuntime(self.store, payload, dependency_factory=self.dependencies, planner=self.planner).run())


def test_concurrency_real_harness_memory_isolation_and_shared_plan(tmp_path, monkeypatch):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch)
    harness = Harness(monkeypatch, store, payload)
    harness.run()
    assert store.state()["status"] == "completed"
    assert harness.peak == 2
    assert harness.plan_calls == 1
    for aid in ("a0", "a1", "a2"):
        assert [qid for agent, qid in harness.calls if agent == aid] == ["Q1", "Q2", "Q3"]
        assert len(store.agent(aid)["conversation"]["interaction_nodes"]) == 3
        contexts = [context for agent, context in harness.contexts if agent == aid]
        assert f"{aid}:Q1" in contexts[1]
        assert not any(f"{other}:Q1" in contexts[1] for other in ("a0", "a1", "a2") if other != aid)
    exported = list(csv.DictReader(io.StringIO(export_csv(store.view()).decode("utf-8-sig"))))
    assert len(exported) == 9
    assert all(row["answer_status"] == "answered" for row in exported)


def test_partial_failure_retry_does_not_replan_or_repeat_answers(tmp_path, monkeypatch):
    project_store, pid, store, payload, _ = setup_run(tmp_path, monkeypatch)
    harness = Harness(monkeypatch, store, payload)
    harness.fail = ("a0", "Q2")
    harness.run()
    assert store.state()["status"] == "failed"
    assert store.agent("a0")["status"] == "failed"
    assert store.agent("a1")["status"] == "completed"
    assert len(store.agent("a0")["conversation"]["interaction_nodes"]) == 1
    old_attempt = store.state()["attempt_id"]
    new_attempt = api.retry_survey(project_store, pid, store.state()["sim_id"], old_attempt)
    assert api.retry_survey(project_store, pid, store.state()["sim_id"], old_attempt) == new_attempt
    assert store.view()["counts"]["queued"] == 1
    harness.fail = None
    harness.run()
    assert store.state()["status"] == "completed"
    assert harness.plan_calls == 1
    counts = Counter(harness.calls)
    assert counts[("a0", "Q1")] == 1
    assert counts[("a0", "Q2")] == 3  # malformed + correction + successful retry
    assert counts[("a1", "Q1")] == 1
    assert len(survey_rows(store.view())) == 9


def test_cancel_after_provider_return_discards_uncommitted_answers(tmp_path, monkeypatch):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch, concurrency=1)
    harness = Harness(monkeypatch, store, payload)
    harness.cancel = True
    harness.run()
    assert store.state()["status"] == "cancelled"
    assert store.view()["counts"]["cancelled"] == 3
    assert len(harness.calls) == 1
    assert not store.agent("a0")["conversation"]["interaction_nodes"]
    rows = survey_rows(store.view())
    assert all(row["answer_status"] in {"cancelled", "not_attempted"} for row in rows)
    assert all(row["answer_status"] == "not_attempted" for row in rows if row["question_id"] != "Q1")


def test_input_sampling_limits_credentials_and_idempotent_start(tmp_path, monkeypatch):
    project_store, pid, store, payload, args = setup_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="only 3 are available"):
        api.start_survey(project_store, **{**args, "agent_count": 4})
    with pytest.raises(RuntimeError, match="already active"):
        api.start_survey(project_store, **args)
    store.update(payload["attempt_id"], status="failed")
    smaller = {**args, "agent_count": 2, "submission_id": "stable_command"}
    new_id = api.start_survey(project_store, **smaller)
    assert api.start_survey(project_store, **smaller) == new_id
    selected = api.get_store(project_store, pid, new_id).input()["agents"]
    assert len({a["agent_id"] for a in selected}) == 2
    assert "apikey" not in json.dumps(store.input())
    raw = read_json_object(store.directory / "input.json")
    raw["concurrency"] = 99
    atomic_write_json(store.directory / "input.json", raw)
    with pytest.raises(ValueError, match="fingerprint"):
        store.input()


def test_checkpoint_conflict_and_liveness(tmp_path, monkeypatch):
    project_store, pid, store, payload, _ = setup_run(tmp_path, monkeypatch)
    harness = Harness(monkeypatch, store, payload)
    harness.run()
    record = store.agent("a0")
    with pytest.raises(RuntimeError, match="terminal"):
        store.commit_agent(payload["attempt_id"], record, expected_revision=record["revision"])
    new_attempt = store.update(payload["attempt_id"], status="running", worker_identity={
        "attempt_id": payload["attempt_id"], "worker_instance_id": "identity", "pid": 123,
        "process_create_time": 1, "host_boot_time": 1})
    monkeypatch.setattr(api, "worker_liveness", lambda *a, **k: SimpleNamespace(status="unknown"))
    assert api.reconcile_survey(project_store, pid, store.state()["sim_id"])["status"] == "running"
    monkeypatch.setattr(api, "worker_liveness", lambda *a, **k: SimpleNamespace(status="dead"))
    assert api.reconcile_survey(project_store, pid, store.state()["sim_id"])["status"] == "failed"


def test_progress_is_monotonic_and_escaped():
    current = reduce_progress({}, {"question_index": 0, "phase": "answering"})
    assert reduce_progress(current, {"question_index": 0, "phase": "memory"}) == current
    assert reduce_progress(current, {"phase": "unknown"}) == current
    next_question = reduce_progress(current, {"question_index": 1, "phase": "memory"})
    assert next_question["question_index"] == 1
    assert reduce_progress(next_question, {"question_index": 0, "phase": "saving"}) == next_question
    view = agent_progress_view("<script>alert(1)</script>", 3, next_question, current)
    assert view.transition == "enter"
    assert "<script>" not in run_progress_view_html(view)
    assert "&lt;script&gt;" in run_progress_view_html(view)


def test_distribution_combo_order_zero_choices_evidence_and_csv(tmp_path, monkeypatch):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch)
    harness = Harness(monkeypatch, store, payload)
    harness.run()
    view = store.view()
    q = question("multi_select")
    view["plan"]["questions"] = [q]
    for index, (aid, record) in enumerate(view["agents"].items()):
        interaction = record["conversation"]["interaction_nodes"][0]
        interaction["survey_answer"] = {"question_id": "Q1", "answer_status": "answered" if index < 2 else "unable_to_answer",
            "selected_option_ids": ["O2", "O1"] if index == 0 else ["O1", "O2"], "answer_text": ""}
        interaction["evidence_chain"] = ["V1"]
        interaction["selected_profile_facts"] = [{"fact_id": "V1", "domain": "income", "value": 'A, "quoted"\nvalue'}]
    result = question_results(view, "Q1")
    assert result["distribution"] == [{"Answer": "First and Second", "Count": 2, "Percent": 100.0}]
    assert result["valid_count"] == 2
    assert result["profile_usage"][0]["respondents"] == 3
    rows = list(csv.DictReader(io.StringIO(export_csv(view).decode("utf-8-sig"))))
    assert json.loads(rows[0]["answer"]) == ["First", "Second"]
    assert json.loads(rows[0]["used_profile_values"])[0]["value"] == 'A, "quoted"\nvalue'
    view["plan"]["questions"][0]["question_type"] = "single_choice"
    for record in view["agents"].values():
        record["conversation"]["interaction_nodes"][0]["survey_answer"]["selected_option_ids"] = ["O1"]
    result = question_results(view, "Q1")
    assert [row["Count"] for row in result["distribution"]] == [2, 0, 0]


@pytest.mark.parametrize("tokens,failed", [(65000, False), (65001, False), (65001, True)])
def test_survey_compaction_threshold_and_recent_context_fallback(monkeypatch, tokens, failed):
    records = [{"interaction_id": "q1", "question_text": "First?", "response_text": "First answer"},
               {"interaction_id": "q2", "question_text": "Second?", "response_text": "Second answer"}]
    original = copy.deepcopy(records)
    calls = []
    def context(summary, records, model):
        return [], [], tokens if len(records) == 2 else 10
    def compact(*args):
        calls.append(args)
        if failed:
            raise RuntimeError("Summary unavailable")
        return {"conversation_purpose_and_current_situation": "Survey memory"}
    monkeypatch.setattr(chat, "_memory_context_for_records", context)
    monkeypatch.setattr(chat, "_run_chat_memory_compaction", compact)
    result = chat.prepare_chat_memory([], records, {}, True, object(), "test", token_limit=65000)
    assert len(calls) == int(tokens > 65000)
    assert result["compacted"] == (tokens > 65000 and not failed)
    assert result["compaction_failed"] == failed
    assert result["memory_state"]["compacted_interaction_count"] == (1 if tokens > 65000 and not failed else 0)
    assert records == original  # The exact saved answers are never replaced by summaries.


def test_runtime_passes_65000_to_every_question_memory(tmp_path, monkeypatch):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch, n=1, concurrency=1)
    harness = Harness(monkeypatch, store, payload)
    original = execution_runtime.prepare_chat_memory
    limits = []
    def memory(*args, **kwargs):
        limits.append(kwargs["token_limit"])
        return original(*args, **kwargs)
    monkeypatch.setattr(execution_runtime, "prepare_chat_memory", memory)
    harness.run()
    assert limits == [65000, 65000, 65000]


def test_runtime_persistence_failure_does_not_deadlock_or_report_success(tmp_path, monkeypatch):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch)
    harness = Harness(monkeypatch, store, payload)
    failures = []
    def fail_progress(attempt_id, event):
        # The required event write always runs. The coalesced state update may
        # correctly be omitted when these fast respondents have already finished.
        failures.append(event)
        raise OSError("Simulated progress disk error")
    monkeypatch.setattr(store, "progress", fail_progress)
    runtime = SurveyRuntime(store, payload, dependency_factory=harness.dependencies, planner=harness.planner)
    asyncio.run(asyncio.wait_for(runtime.run(), timeout=5))
    assert failures
    assert store.state()["status"] == "failed"


def test_start_and_agent_checkpoints_preserve_builder_artifacts(tmp_path, monkeypatch):
    project_store = PreSimulationProjectStore(tmp_path / "projects")
    pid = project_store.ensure_default_project().project_id
    directory = project_store.builder_paths(pid, "pathway_builder").builder_dir
    artifacts = [directory / name for name in ("pathways.csv", "simulation_ready.csv", "bundle.json")]
    for artifact in artifacts:
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"frozen publication bytes\n")
    before = {path: path.read_bytes() for path in artifacts}
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch, n=1, concurrency=1)
    Harness(monkeypatch, store, payload).run()
    assert {path: path.read_bytes() for path in artifacts} == before
    assert project_store.load_project(pid).execution_lock is None


def test_cancel_is_idempotent_and_checkpoint_revision_conflicts(tmp_path, monkeypatch):
    project_store, pid, store, payload, _ = setup_run(tmp_path, monkeypatch)
    aid = payload["attempt_id"]
    record = {"agent_id": "a0", "status": "queued", "revision": -1, "conversation": {}}
    committed = store.commit_agent(aid, record, expected_revision=-1)
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        store.commit_agent(aid, record, expected_revision=-1)
    assert store.agent("a0") == committed
    api.cancel_survey(project_store, pid, store.state()["sim_id"], aid)
    before = (store.attempt_dir() / "cancel.json").read_bytes()
    api.cancel_survey(project_store, pid, store.state()["sim_id"], aid)
    assert (store.attempt_dir() / "cancel.json").read_bytes() == before


def test_survey_ui_is_read_command_only_and_retains_legacy_monitor():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "pre_simulation" / "pathway_builder"
    main = (root / "memory_pathway_ui.py").read_text()
    ui = (root / "survey" / "ui.py").read_text()
    assert "_render_survey_with_profiles(" in main
    assert "if not view.state.is_terminal:" in main
    assert 'select_value("Question_id"' in ui
    assert 'select_value("Agent profile"' in ui
    assert 'st.progress(view["processed"] / max(1, view["total"])' in ui
    assert "@st.fragment(run_every=0.5 if active or settling else None)" in ui
    assert 'stamp - cache["progress_read_at"] >= 2.0' in ui
    for forbidden in (".generate(", "execute_current_plan_task(", "commit_agent(", "prepare_chat_memory("):
        assert forbidden not in ui
    for filename in ("runner.py", "store.py", "api.py", "questions.py", "results.py", "answers.py"):
        assert "import streamlit" not in (root / "survey" / filename).read_text()
