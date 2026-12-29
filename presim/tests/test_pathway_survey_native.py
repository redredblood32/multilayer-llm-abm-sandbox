"""Native harness integration: real coordinator, contracts, retrieval and checkpoints."""
import asyncio
import copy
import csv
import io
import json
import threading
import time
import multiprocessing
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest

from pre_simulation.pathway_builder.survey import api, runner
from pre_simulation.pathway_builder.survey.harness import HARNESS_VERSION
from pre_simulation.pathway_builder.survey.harness import memory
from pre_simulation.pathway_builder.survey.harness.calls import call, QuestionFailed, Cancelled
from pre_simulation.pathway_builder.survey.harness.contracts import validate_answer, stages, ContractError
from pre_simulation.pathway_builder.survey.harness.execution import (
    Dependencies, execute_question, invocation_for, apply_result, Result, QuestionContext,
)
from pre_simulation.pathway_builder.survey.harness.prompts import worked_examples, responder_system
from pre_simulation.pathway_builder.survey.read_model import graph_interactions, table_rows
from pre_simulation.pathway_builder.survey.results import question_results, export_csv, survey_rows
from pre_simulation.pathway_builder.survey.json_io import diagnostic_scope
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAGRegistry, ChatRAGSettings
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, read_json_object, json_fingerprint


QUESTIONS = [
    {"question_id": "start", "question": "Choose your main factor.", "question_type": "single_choice", "options": [{"id": "C", "label": "Cost"}, {"id": "T", "label": "Time"}], "min_selections": 1, "max_selections": 1},
    {"question_id": "follow", "question": "Which factors matter after your previous answer?", "question_type": "multi_select", "options": [{"id": "C", "label": "Cost"}, {"id": "T", "label": "Time"}], "min_selections": 1, "max_selections": 2},
    {"question_id": "explain", "question": "Explain your earlier answers.", "question_type": "free_text", "options": [], "min_selections": None, "max_selections": None},
]
DESC = {"provider": "ollama", "model": "fixture", "timeout": 1, "request_kwargs": {}}


class Encoder:
    def encode(self, texts, **kwargs):
        import numpy as np
        return np.array([[1., 0., 1.] for _ in texts])


class Fixture:
    def __init__(self, tmp_path, monkeypatch, count=3, concurrency=2, *, batched=True, questions=None, enriched=True,
                 respondent_design="pathway", load_profile=None):
        self.questions = copy.deepcopy(QUESTIONS if questions is None else questions)
        self.projects = PreSimulationProjectStore(tmp_path / "projects")
        self.pid = self.projects.ensure_default_project().project_id
        monkeypatch.setattr(api, "launch_detached_worker", lambda **kw: SimpleNamespace(pid=99999999))
        self.ids = [f"owner{i}" for i in range(count)]
        self.sid = api.prepare_survey(self.projects, project_id=self.pid, completed_run_id="source_run",
            survey={"questions": self.questions, "instructions": "Use your own characteristics.", "text": ""},
            agent_ids=self.ids, load_profile=load_profile or (lambda aid: {"profile": {"constraint": f"private-{aid}"},
                "variable_names": ["constraint"], "pathways": [{"kind": "pathway", "variables": ["constraint"], "reasonings": [f"Mechanism private-{aid}"]}]}), respondent_design=respondent_design,
            agent_count=count, concurrency=concurrency, planner_descriptor=DESC, decomposition_descriptor=DESC,
            chat_descriptor=DESC, embedding_settings={})
        self.store = api.get_store(self.projects, self.pid, self.sid)
        if not batched or not enriched:
            request = self.store.input()
            if not batched:
                request.pop("decomposition_batch_version", None)
            request.pop("evidence_context_version", None)
            request.pop("responder_policy", None)
            atomic_write_json(self.store.directory / "input.json", request)
            self.store.update(self.store.state()["attempt_id"], input_fingerprint=json_fingerprint(request))
        self.payloads, self.calls = [], []
        self.active = self.peak = self.plans = 0
        self.lock = threading.Lock()
        self.fail = None
        self.cancel = False
        self.results = []
        self.registry = ChatRAGRegistry(encoder_factory=lambda settings: Encoder())
        fixture = self
        class Planner:
            def generate(self, prompt, **kwargs):
                fixture.plans += 1
                assert not any(a in prompt for a in fixture.ids)
                return json.dumps({"questions": fixture.questions})
        monkeypatch.setattr(runner, "_build_client", lambda descriptor: Planner())

    def dependencies(self, aid, callback):
        fixture = self
        base = aid.removesuffix("::profile_only")
        class Client:
            def __init__(self, role):
                self.role = role
            def generate(self, text, system_message="", **kwargs):
                payload = json.JSONDecoder().raw_decode(text)[0]
                role = "memory_summary" if "historical_answers" in payload else self.role
                fixture.payloads.append((aid, role, payload))
                assert payload["agent_id"] == base
                for other in fixture.ids:
                    if other != base:
                        assert f"private-{other}" not in json.dumps(payload)
                if role == "memory_summary":
                    return json.dumps({"summaries": [{"id": r["id"], "summary": f"Historical answer private-{base}"} for r in payload["historical_answers"]]})
                if role == "decomposition" and "requested_questions" in payload:
                    return json.dumps({"questions": {q["question_id"]: {
                        "tier_1": [{"domain": "constraint", "role": "context",
                                    "queries": ["How does this constraint affect the choice?"]}],
                        "tier_2": []} for q in payload["requested_questions"]}})
                q = payload["current_question"]
                assert list(payload)[-1] == "current_question"
                if role == "decomposition":
                    if "TIER 1" in system_message:
                        return json.dumps({"tier_1": [{"domain": "constraint", "role": "context",
                            "queries": ["How does this constraint affect the choice?"]}], "tier_2": []})
                    return json.dumps({"profile_fields": [{"domain": "constraint", "role": "context"}],
                                       "queries": [{"domains": ["constraint"], "question": "How does this constraint affect the choice?"}]})
                fixture.calls.append((aid, q["question_id"]))
                with fixture.lock:
                    fixture.active += 1
                    fixture.peak = max(fixture.peak, fixture.active)
                time.sleep(0.025 if aid.endswith("0") else 0.01)
                with fixture.lock:
                    fixture.active -= 1
                if fixture.cancel:
                    atomic_write_json(fixture.store.attempt_dir() / "cancel.json", {})
                if fixture.fail == (aid, q["question_id"]):
                    return "{}"
                ids = ["V1"] + [r["id"] for r in payload.get("answer_ledger", [])] + (["P1"] if payload.get("pathways") else [])
                free = q["question_type"] == "free_text"
                answer = {"question_id": q["question_id"], "answer_status": "answered",
                    "selected_option_ids": [] if free else ["T", "C"] if q["question_type"] == "multi_select" else ["C"],
                    "answer_text": f"private-{base}" if free else "", "response": f"This follows my constraints private-{base}",
                    "evidence_chain": ids, "reasoning_steps": [{"evidence_id": i, "stage": s, "contribution": f"Supports my answer private-{base}"} for i, s in zip(ids, stages(len(ids)))]}
                if not asks_steps(text):
                    answer.pop("reasoning_steps")
                delta = kwargs.get("on_text_delta")
                if delta:
                    delta(json.dumps(answer))
                return json.dumps(answer)
        return Dependencies(Client("decomposition"), Client("responder"), DESC, DESC, self.registry,
                            ChatRAGSettings(model_name="fixture"), should_cancel=lambda: self.store.cancelled(self.store.state()["attempt_id"]), on_progress=callback)

    def run(self, execute_task=None):
        payload = read_json_object(self.store.attempt_dir() / "input.json")
        asyncio.run(runner.SurveyRuntime(self.store, payload, dependency_factory=self.dependencies, execute_task=execute_task).run())

    def approve(self):
        self.run()
        assert self.store.state()["status"] == "awaiting_review"
        api.approve_survey(self.projects, self.pid, self.sid, self.store.state()["plan_fingerprint"])


def test_worked_examples_and_removed_prose_constraints():
    for item in worked_examples():
        value = copy.deepcopy(item["output"])
        value["response"] = "One paragraph.\n\nTwo.\n\nThree, with the literal word evidence and V1."
        assert validate_answer(value, item["current_question"], item["evidence"])


def test_revised_examples_ground_direct_answers_and_keep_answer_shapes():
    single, multiple, free, unable = worked_examples()
    assert single["output"]["selected_option_ids"] == ["A"]
    assert "Cost matters" in single["evidence"]["V1"]["value"]
    assert single["output"]["answer_text"] == ""
    assert multiple["output"]["selected_option_ids"] == ["A", "B"]
    assert multiple["output"]["evidence_chain"] == ["V1", "L1", "P1"]
    assert free["output"]["answer_text"] == free["evidence"]["V1"]["value"]
    assert free["output"]["selected_option_ids"] == []
    assert free["output"]["evidence_chain"] == ["V1"]
    assert unable["output"]["answer_status"] == "unable_to_answer"
    assert unable["output"]["selected_option_ids"] == []
    assert unable["output"]["answer_text"] == ""
    for sample in (single, multiple, free, unable):
        assert validate_answer(sample["output"], sample["current_question"], sample["evidence"])


@pytest.mark.parametrize("sample_index, change", [
    (2, {"selected_option_ids": ["A"]}),
    (2, {"answer_text": ""}),
    (3, {"selected_option_ids": ["A"]}),
    (3, {"answer_text": "An unsupported answer"}),
])
def test_free_text_and_abstention_keep_empty_field_contracts(sample_index, change):
    sample = worked_examples()[sample_index]
    with pytest.raises(ContractError):
        validate_answer({**sample["output"], **change}, sample["current_question"], sample["evidence"])


def test_installed_responder_prompt_reaches_native_execution_and_correction(tmp_path, monkeypatch):
    """Observe the actual coordinator call path; fixture output is not a model eval."""
    f = Fixture(tmp_path, monkeypatch, count=1, concurrency=1)
    f.approve()
    original = f.dependencies
    captured = []

    def dependencies(aid, callback):
        deps = original(aid, callback)
        wrapped = deps.chat_client

        class Capture:
            def generate(self, text, **kwargs):
                payload = json.JSONDecoder().raw_decode(text)[0]
                if "current_question" in payload:
                    captured.append((copy.deepcopy(payload), text, kwargs["system_message"]))
                    if len(captured) == 1:
                        return "{}"
                return wrapped.generate(text, **kwargs)

        deps.chat_client = Capture()
        return deps

    f.dependencies = dependencies
    f.run()
    assert f.store.state()["status"] == "completed"
    assert len(captured) == 4
    assert captured[0][0] == captured[1][0]
    assert "Correction required" not in captured[0][1]
    assert "Correction required" in captured[1][1]
    for payload, text, system in captured:
        assert system == responder_system(payload["current_question"], steps=False)
        assert "reasoning_steps" not in system and "reasoning_steps" not in text
        assert "F means framing evidence" in system
        assert "A prior answer alone does not determine a renewed behavioural choice" in system
        assert list(payload)[-1] == "current_question"
        assert text.count("Required output JSON schema:") == 1
    assert len(f.store.agent("owner0")["answers"]) == 3


@pytest.mark.parametrize("change", [
    {"question_id": "wrong"}, {"selected_option_ids": ["bad"]}, {"selected_option_ids": ["A", "A"]},
    {"evidence_chain": ["q1"]}, {"evidence_chain": ["V1", "V1"]},
    {"reasoning_steps": [{"evidence_id": "V1", "stage": "framing", "contribution": "x"}, {"evidence_id": "V1", "stage": "decision", "contribution": "x"}]},
    {"context_interactions": []}, {"answer_text": "wrong"},
])
def test_observed_contract_failures_remain_rejected(change):
    sample = worked_examples()[0]
    with pytest.raises(ContractError):
        validate_answer({**sample["output"], **change}, sample["current_question"], sample["evidence"])


def test_real_coordinator_rolling_context_isolation_and_read_models(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch)
    f.approve()
    f.run()
    assert f.store.state()["status"] == "completed", [f.store.agent(a)["error"] for a in f.ids]
    assert f.peak == 2 and f.plans == 1
    assert f.store.input()["harness_version"] == HARNESS_VERSION
    assert read_json_object(f.store.attempt_dir() / "input.json")["harness_version"] == HARNESS_VERSION
    for aid in f.ids:
        record = f.store.agent(aid)
        assert "conversation" not in record and record["next_question_index"] == 3
        assert [q for a, q in f.calls if a == aid] == [q["question_id"] for q in QUESTIONS]
        for index, (_, role, payload) in enumerate([p for p in f.payloads if p[0] == aid and p[1] == "responder"]):
            assert len(payload.get("answer_ledger", [])) == index
            assert [r["id"] for r in payload.get("answer_ledger", [])] == [f"L{i + 1}" for i in range(index)]
            assert not any(key in json.dumps(payload) for key in ["attempt_id", "fingerprint", "revision", "context_interactions", "source_item_index"])
        for unit in record["answers"]:
            assert all(e["owner"]["agent_id"] == aid for e in unit["catalogue"].values())
        graph = graph_interactions(record, "follow")
        assert graph[0]["interaction_id"] == "L1"
        assert graph[-1]["ledger_sources"]["L1"]["question_id"] == "start"
    result = question_results(f.store.view(), "follow")
    assert result["distribution"] == [{"Answer": "Cost and Time", "Count": 3, "Percent": 100.0}]
    assert sum(r["respondents"] for r in result["pathway_usage"]) == 3  # No recursive L evidence.
    rows = list(csv.DictReader(io.StringIO(export_csv(f.store.view()).decode("utf-8-sig"))))
    assert len(rows) == 9
    assert json.loads(next(r for r in rows if r["question_id"] == "follow")["answer"]) == ["Cost", "Time"]


def test_partial_failure_retry_preserves_commits_and_renders_arrow(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch)
    f.approve()
    f.fail = ("owner0", "follow")
    f.run()
    assert f.store.state()["status"] == "failed"
    before = copy.deepcopy(f.store.agent("owner0")["answers"])
    assert len(before) == 1
    result = question_results(f.store.view(), "follow")
    pa.Table.from_pandas(pd.DataFrame(table_rows(result["rows"])))
    assert result["valid_count"] == 2
    old = f.store.state()["attempt_id"]
    aid = api.retry_survey(f.projects, f.pid, f.sid, old)
    assert api.retry_survey(f.projects, f.pid, f.sid, old) == aid
    f.fail = None
    f.run()
    assert f.store.state()["status"] == "completed" and f.plans == 1
    assert f.store.agent("owner0")["answers"][:1] == before
    counts = Counter(f.calls)
    assert counts[("owner0", "start")] == 1 and counts[("owner0", "follow")] == 4
    assert counts[("owner1", "follow")] == 1


def test_misrouted_and_stale_result_envelopes_are_rejected(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2)
    f.approve()
    def swap(inv, record, source, shared, deps):
        result = execute_question(inv, record, source, shared, deps)
        return replace(result, invocation=replace(inv, agent_id="somebody_else"))
    f.run(swap)
    assert all(not f.store.agent(a)["answers"] for a in f.ids)
    assert all("Misrouted" in f.store.agent(a)["error"] for a in f.ids)


def test_cancel_discards_uncommitted_result(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2, concurrency=1)
    f.approve()
    f.cancel = True
    f.run()
    assert f.store.state()["status"] == "cancelled"
    assert not f.store.agent("owner0")["answers"]
    assert all(r["answer_status"] != "answered" for r in survey_rows(f.store.view()))


def test_checkpoint_rejects_other_owner_and_changed_history(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    f.fail = ("owner0", "follow")
    f.run()
    old = f.store.state()["attempt_id"]
    api.retry_survey(f.projects, f.pid, f.sid, old)
    record = f.store.agent("owner0")
    record["status"] = "running"
    tampered = copy.deepcopy(record)
    tampered["answers"][0]["answer"]["response"] = "changed"
    with pytest.raises(ValueError, match="preserve"):
        f.store.commit_agent(f.store.state()["attempt_id"], tampered, expected_revision=record["revision"])
    tampered = copy.deepcopy(record)
    tampered["source_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="owner/source"):
        f.store.commit_agent(f.store.state()["attempt_id"], tampered, expected_revision=record["revision"])


def test_memory_compression_and_failure_fallback_are_bounded_and_owned(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    f.run()
    record = f.store.agent("owner0")
    for unit in record["answers"]:
        unit["answer"]["response"] = "private-owner0 " * 300
    before = copy.deepcopy(record["answers"])
    deps = f.dependencies("owner0", lambda **kw: None)
    deps.memory_token_limit = 400
    monkeypatch.setattr(memory, "RECENT_TAIL", 100)
    projected, state = memory.project_memory(record, "Instructions", deps)
    assert state["compaction_count"] == 1 and state["estimated_tokens"] <= 400
    assert [r["id"] for r in projected] == ["L1", "L2", "L3"]
    assert record["answers"] == before
    class Broken:
        def generate(self, *args, **kwargs):
            raise RuntimeError("summary unavailable")
    deps.chat_client = Broken()
    diagnostics = []
    with diagnostic_scope(diagnostics.append):
        projected, state = memory.project_memory(record, "", deps)
    assert state["fallback"] and state["estimated_tokens"] <= 400
    assert any(e.get("event") == "memory_fallback" for e in diagnostics)
    assert record["answers"] == before


def test_immutable_context_snapshot():
    context = QuestionContext(None, '{"agent_id":"A"}', '{"V1":{"value":"A"}}')
    context.payload["agent_id"] = "B"
    context.catalogue["V1"]["value"] = "B"
    assert context.payload["agent_id"] == context.catalogue["V1"]["value"] == "A"


def test_json_key_sorting_cannot_reassign_graph_fact_ids():
    from pre_simulation.pathway_builder.survey.harness import CHECKPOINT_VERSION
    from pre_simulation.pathway_builder.survey.read_model import graph_profile
    from pre_simulation.pathway_builder.agents.chat_agent import enumerate_profile_facts
    source = json.loads(json.dumps({"profile": {"budget": "low", "time": "ample", "preference": "bus"},
                                   "variable_names": ["budget", "time", "preference"]}, sort_keys=True))
    facts = enumerate_profile_facts(graph_profile(source, {"schema_version": CHECKPOINT_VERSION}))
    assert [(f["fact_id"], f["domain"]) for f in facts] == [("V1", "budget"), ("V2", "time"), ("V3", "preference")]


def _recovery_child(directory, child):
    # Spawn starts with a fresh lock/client registry, as the production worker does.
    from pre_simulation.pathway_builder.survey.store import SurveyStore
    f = Fixture.__new__(Fixture)
    f.store = SurveyStore(directory)
    f.ids = [a["agent_id"] for a in f.store.input()["agents"]]
    f.payloads, f.calls, f.results = [], [], []
    f.active = f.peak = f.plans = 0
    f.lock = threading.Lock()
    f.fail, f.cancel = None, False
    f.registry = ChatRAGRegistry(encoder_factory=lambda settings: Encoder())
    def blocked(inv, record, source, shared, deps):
        if inv.question_index == 1:
            child.send("q2_started")
            time.sleep(30)
        return execute_question(inv, record, source, shared, deps)
    f.run(blocked)


def test_worker_death_resumes_after_last_commit(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1, concurrency=1)
    f.approve()
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_recovery_child, args=(str(f.store.directory), child))
    process.start()
    try:
        assert parent.poll(15), "Worker did not reach its second question"
        assert parent.recv() == "q2_started"
        before = copy.deepcopy(f.store.agent("owner0")["answers"])
        assert len(before) == 1
        import psutil
        state = f.store.state()
        f.store.update(state["attempt_id"], worker_identity={"attempt_id": state["attempt_id"],
            "worker_instance_id": state["worker_instance_id"], "pid": process.pid,
            "process_create_time": psutil.Process(process.pid).create_time(), "host_boot_time": api.current_host_boot_time()})
        process.terminate()
        process.join(5)
        assert not process.is_alive()
        assert api.reconcile_survey(f.projects, f.pid, f.sid)["status"] == "failed"
        api.retry_survey(f.projects, f.pid, f.sid, state["attempt_id"])
        f.run()
        assert f.store.state()["status"] == "completed"
        assert f.store.agent("owner0")["answers"][:1] == before
        assert not any(q == "start" for _, q in f.calls)  # Child's committed Q1 was not replayed.
        assert f.plans == 1
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        parent.close()
        child.close()


def test_cross_source_retrieval_is_rejected_before_responder(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRetrievalResult
    original = f.dependencies
    def deps(aid, callback):
        value = original(aid, callback)
        value.retrieve = lambda **kw: ChatRetrievalResult(enumerated_pathways=[{"pid": 1, "reasoning": "foreign-person"}])
        return value
    f.dependencies = deps
    f.run()
    assert not f.calls
    assert "does not belong" in f.store.agent("owner0")["error"]


def test_validation_collects_membership_and_stage_errors_together():
    sample = worked_examples()[0]
    value = copy.deepcopy(sample["output"])
    value["evidence_chain"] = ["q1"]
    value["reasoning_steps"][0]["stage"] = "framing"
    with pytest.raises(ContractError) as exc:
        validate_answer(value, sample["current_question"], sample["evidence"])
    assert "allowed" in str(exc.value) and "pairs in order" in str(exc.value)


def test_three_content_attempts_transport_budget_and_truncation():
    sample = worked_examples()[0]
    class Client:
        last_response_package = {}
        def __init__(self, values):
            self.values, self.calls = iter(values), []
        def generate(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            value = next(self.values)
            if isinstance(value, Exception):
                raise value
            return value
    deps = SimpleNamespace(should_cancel=lambda: False)
    client = Client([TimeoutError("timeout"), "{}", "{}", json.dumps(sample["output"])])
    value = call(client, "payload", "system", {"tools": [], "temperature": .6},
                 lambda x: validate_answer(x, sample["current_question"], sample["evidence"]), "responder", deps)
    assert value == sample["output"] and len(client.calls) == 4
    assert "Correction required" in client.calls[-1][0]
    assert "tools" not in client.calls[-1][1]["request_kwargs"]
    client = Client([json.dumps(sample["output"])])
    client.last_response_package = {"finish_reason": "length"}
    with pytest.raises(QuestionFailed, match="incomplete"):
        call(client, "p", "s", {}, lambda x: x, "responder", deps)
    assert len(client.calls) == 1


def test_exact_memory_boundary_and_conservative_tokenizer_fallback(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    f.run()
    record = f.store.agent("owner0")
    deps = f.dependencies("owner0", lambda **kw: None)
    rows = memory.ledger_rows(record["answers"])
    deps.memory_token_limit = memory.tokens(rows, "fixture")
    _, state = memory.project_memory(record, "", deps)
    assert state["compaction_count"] == 0
    deps.memory_token_limit -= 1
    monkeypatch.setattr(memory, "RECENT_TAIL", 1)
    _, state = memory.project_memory(record, "", deps)
    assert state["compaction_count"] == 1
    monkeypatch.setattr(memory, "encoding", lambda model: None)
    assert memory.tokens(["Unicode 🌏"]) >= len("Unicode 🌏".encode())


def test_preview_role_identity_and_stale_envelope_revision(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.llm.preview_context import ObservedClient
    events = []
    f = Fixture(tmp_path, monkeypatch, count=2)
    f.approve()
    original = f.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        deps.chat_client = ObservedClient(deps.chat_client, events.append, "responder")
        deps.decomposition_client = ObservedClient(deps.decomposition_client, events.append, "decomposition")
        return deps
    f.dependencies = dependencies
    snapshots = []
    def capture(inv, record, source, shared, deps):
        result = execute_question(inv, record, source, shared, deps)
        snapshots.append((inv, record, result))
        return result
    f.run(capture)
    assert f.store.state()["status"] == "completed"
    assert events
    for e in events:
        assert e["sim_id"] == f.sid and e["attempt_id"] == f.store.state()["attempt_id"]
        if e["role"] == "decomposition":
            assert e["question_id"] is None
            assert e["question_ids"] == [q["question_id"] for q in QUESTIONS]
        else:
            assert e["question_id"] in {q["question_id"] for q in QUESTIONS}
        assert e["role"] in {"decomposition", "responder"}
        other = "owner1" if e["agent_id"] == "owner0" else "owner0"
        assert f"private-{other}" not in e["text"]
    inv, record, result = snapshots[0]
    with pytest.raises(ValueError, match="stale"):
        apply_result({**record, "revision": record["revision"] + 1}, inv, result, 3)
    with pytest.raises(ValueError, match="Misrouted"):
        apply_result(record, replace(inv, attempt_id="old"), result, 3)


def asks_steps(text):
    """Fake responders follow the request contract: chain-only schemas omit reasoning_steps."""
    return '"reasoning_steps"' in text.rpartition("Required output JSON schema:")[2]
