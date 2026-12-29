"""Independent batched contracts, production ordering, durable recovery and cards."""
import copy
import json
from collections import Counter

import pytest
from jsonschema import Draft202012Validator

from test_pathway_survey_native import Fixture, QUESTIONS, asks_steps
from pre_simulation.pathway_builder.survey import api
from pre_simulation.pathway_builder.survey.harness import batch_decomposition as batch, decomposition_v2
from pre_simulation.pathway_builder.survey.harness import preparation, execution
from pre_simulation.pathway_builder.survey.harness.contracts import stages as answer_stages
from pre_simulation.pathway_builder.survey.json_io import parse_json
from pre_simulation.pathway_builder.survey.resume import Preparation, read_preparation_manifest, preparation_path
from pre_simulation.pathway_builder.survey.reader import SurveyReader
from pre_simulation.pathway_builder.survey.progress import reduce_progress, accepts_progress, compact_agent_view
from pre_simulation.pathway_builder.survey.live_view import merge_preview
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAG, ChatRetrievalResult, enumerate_pathways
from pre_simulation.shared.run_progress_panel import run_progress_view_html
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint


def questions(count):
    return [{**copy.deepcopy(QUESTIONS[2]), "question_id": f"Q{i + 1}",
             "question": f"Explain constraint {i + 1}."} for i in range(count)]


def body(domain="budget", query="How does affordability constrain travel?"):
    return {"tier_1": [{"domain": domain, "role": "context", "queries": [query]}], "tier_2": []}


def rewrite_request(f, request):
    atomic_write_json(f.store.directory / "input.json", request)
    f.store.update(f.store.state()["attempt_id"], input_fingerprint=json_fingerprint(request))


def retry(f):
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
    f.run()


@pytest.mark.parametrize("domains", [[], ["budget", "mobility"]])
def test_schema_references_and_independent_normalization(domains):
    qs = questions(2)
    contract = batch.schema(domains, qs)
    Draft202012Validator.check_schema(contract)
    empty = {"tier_1": [], "tier_2": []}
    value = {"questions": {"Q2": body("mobility") if domains else empty,
                           "Q1": body() if domains else empty}}
    Draft202012Validator(contract).validate(value)
    normalized = batch.normalize(value, domains, qs)
    assert list(normalized) == ["Q1", "Q2"]
    for q in qs:
        assert normalized[q["question_id"]] == decomposition_v2.normalize(
            value["questions"][q["question_id"]], domains, active_question=q["question"])
    if domains:
        # Identical query text remains separate with its own domain in each question.
        assert normalized["Q1"]["queries"][0]["domains"] == ["budget"]
        assert normalized["Q2"]["queries"][0]["domains"] == ["mobility"]
    else:
        assert normalized["Q1"]["queries"][0]["question"] != normalized["Q2"]["queries"][0]["question"]


@pytest.mark.parametrize("change", ["missing", "extra", "shared", "field", "domain", "role", "query", "root_extra"])
def test_invalid_batch_is_rejected_as_a_whole(change):
    value = {"questions": {"Q1": body(), "Q2": body()}}
    if change == "missing":
        del value["questions"]["Q2"]
    elif change == "extra":
        value["questions"]["Q3"] = body()
    elif change == "shared":
        value = body()
    elif change == "root_extra":
        value["answer"] = "invented"
    else:
        entry = value["questions"]["Q2"]["tier_1"][0]
        entry.update({"field": {"value": 42}, "domain": {"domain": "invented"},
                      "role": {"role": "invented"}, "query": {"queries": [5]}}[change])
    with pytest.raises(ValueError):
        batch.normalize(value, ["budget"], questions(2))


@pytest.mark.parametrize("raw", [
    '{"questions":{"Q1":{"tier_1":[],"tier_2":[]},"Q1":{"tier_1":[],"tier_2":[]}}}',
    '{"questions":{"Q1":{"tier_1":[],"tier_1":[],"tier_2":[]}}}',
    '{"questions":{}} {"questions":{}}', '{"questions":NaN}',
])
def test_strict_batch_json_rejects_lossy_input(raw):
    with pytest.raises(ValueError):
        parse_json(raw)


def test_quotas_are_per_question_soft_and_prompt_forbids_pooling():
    fields = [f"v{i}" for i in range(12)]
    value = {"tier_1": [{"domain": fields[0], "role": "direct_candidate", "queries": ["A", "B", "C"]}],
             "tier_2": [{"domain": v, "queries": [v, v + " extra"]} for v in fields[1:]]}
    normalized = batch.normalize({"questions": {"Q1": value, "Q2": value}}, fields, questions(2))
    assert len(normalized["Q1"]["profile_fields"]) == 12
    assert len(normalized["Q2"]["queries"]) == 25
    assert decomposition_v2.INSTRUCTIONS in batch.INSTRUCTIONS
    assert "never to the batch" in batch.INSTRUCTIONS
    assert "Never deduplicate across questions" in batch.INSTRUCTIONS
    assert "no historical answers" in batch.INSTRUCTIONS


@pytest.mark.parametrize("count", [1, 5, 6, 10, 12])
def test_real_coordinator_prepares_all_before_answering(tmp_path, monkeypatch, count):
    f = Fixture(tmp_path, monkeypatch, count=2, questions=questions(count))
    f.approve()
    order = {aid: [] for aid in f.ids}
    original = f.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        for attr, role in [("decomposition_client", "decompose"), ("chat_client", "answer")]:
            client = getattr(deps, attr)
            generate = client.generate
            def traced(text, _generate=generate, _role=role, **kwargs):
                payload = json.JSONDecoder().raw_decode(text)[0]
                order[aid].append(_role)
                if _role == "decompose":
                    assert "answer_ledger" not in payload and "current_question" not in payload
                    assert 1 <= len(payload["requested_questions"]) <= 5
                return _generate(text, **kwargs)
            client.generate = traced
        retrieve = ChatRAG(deps.rag_registry, deps.rag_settings).retrieve
        def traced_retrieval(**kwargs):
            order[aid].append("retrieve")
            assert kwargs["per_query_limit"] == 10 and kwargs["total_pathway_limit"] == 60
            return retrieve(**kwargs)
        deps.retrieve = traced_retrieval
        return deps
    f.dependencies = dependencies
    f.run()
    assert f.store.state()["status"] == "completed", [f.store.agent(a)["error"] for a in f.ids]
    for aid in f.ids:
        assert order[aid] == ["decompose"] * ((count + 4) // 5) + ["retrieve"] * count + ["answer"] * count
        answers = f.store.agent(aid)["answers"]
        assert [a["question"]["question_id"] for a in answers] == [q["question_id"] for q in questions(count)]
        for index, answer in enumerate(answers):
            assert {k for k in answer["catalogue"] if k.startswith("L")} == {f"L{i + 1}" for i in range(index)}
        manifest = read_preparation_manifest(f.store, aid)
        assert len(manifest["stages"]) == count + (count + 4) // 5


def test_contrasting_question_packages_are_never_mixed(tmp_path, monkeypatch):
    qs = questions(2)
    qs[0]["question"], qs[1]["question"] = "How does your budget affect travel?", "How does mobility affect travel?"
    f = Fixture(tmp_path, monkeypatch, count=2, questions=qs)
    request = f.store.input()
    for source in request["agents"]:
        source["variable_names"] = ["budget", "mobility"]
        source["profile"] = {"budget": f"budget-{source['agent_id']}", "mobility": f"mobility-{source['agent_id']}"}
        source["pathways"] = [{"kind": "pathway", "variables": [d], "reasonings": [f"Mechanism {d}-{source['agent_id']}"]}
                              for d in source["variable_names"]]
        source.pop("fingerprint")
        source["fingerprint"] = json_fingerprint(source)
    rewrite_request(f, request)
    f.approve()
    original = f.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        class Decomposition:
            def generate(self, text, **kwargs):
                return json.dumps({"questions": {"Q2": body("mobility", "Mobility constraints"),
                                                 "Q1": body("budget", "Budget constraints")}})
        deps.decomposition_client = Decomposition()
        def retrieve(**kwargs):
            domain = kwargs["queries"][0].domains[0]
            paths = [p for p in enumerate_pathways(kwargs["pathways"]) if domain in p["variables"]]
            return ChatRetrievalResult(enumerated_pathways=paths, queries=kwargs["queries"], pathspace_count=2)
        deps.retrieve = retrieve
        generate = deps.chat_client.generate
        def answer(text, **kwargs):
            payload = json.JSONDecoder().raw_decode(text)[0]
            i = 1 if payload["current_question"]["question_id"] == "Q1" else 2
            domain = "budget" if i == 1 else "mobility"
            assert payload["profile_facts"] == [{"id": f"V{i}", "field": domain,
                                                  "value": f"{domain}-{aid}", "role": "context"}]
            assert [p["id"] for p in payload["pathways"]] == [f"P{i}"]
            value = json.loads(generate(text, **kwargs))
            ids = [f"V{i}", *[r["id"] for r in payload.get("answer_ledger", [])], f"P{i}"]
            value["evidence_chain"] = ids
            if asks_steps(text):
                value["reasoning_steps"] = [{"evidence_id": eid, "stage": stage, "contribution": "Grounds my answer."}
                                             for eid, stage in zip(ids, answer_stages(len(ids)))]
            return json.dumps(value)
        deps.chat_client.generate = answer
        return deps
    f.dependencies = dependencies
    f.run()
    assert f.store.state()["status"] == "completed", [f.store.agent(a)["error"] for a in f.ids]


@pytest.mark.parametrize("failure", ["decompose", "retrieve", "cancel"])
def test_preparation_recovery_reuses_completed_batches_and_packages(tmp_path, monkeypatch, failure):
    f = Fixture(tmp_path, monkeypatch, count=1, questions=questions(6))
    f.approve()
    counts = Counter()
    failing = [True]
    original = f.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        generate = deps.decomposition_client.generate
        def decompose(text, **kwargs):
            payload = json.JSONDecoder().raw_decode(text)[0]
            key = payload["requested_questions"][0]["question_id"]
            counts[key] += 1
            if failing[0] and failure == "decompose" and key == "Q6":
                raise RuntimeError("Injected second batch failure")
            return generate(text, **kwargs)
        deps.decomposition_client.generate = decompose
        retrieve = ChatRAG(deps.rag_registry, deps.rag_settings).retrieve
        def retrieve_one(**kwargs):
            counts["retrieval"] += 1
            if failing[0] and counts["retrieval"] == 3:
                if failure == "retrieve":
                    raise RuntimeError("Injected third retrieval failure")
                if failure == "cancel":
                    api.cancel_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
            return retrieve(**kwargs)
        deps.retrieve = retrieve_one
        return deps
    f.dependencies = dependencies
    f.run()
    assert not f.calls
    assert f.store.agent("owner0")["next_question_index"] == 0
    assert f.store.state()["status"] == ("cancelled" if failure == "cancel" else "failed")
    manifest = read_preparation_manifest(f.store, "owner0")
    saved_refs = dict(manifest["stages"])
    snapshot = SurveyReader(f.store.directory).progress()["agents"]["owner0"]["last_progress"]
    assert snapshot["pipeline_stage"] == ("preparing" if failure == "decompose" else "retrieving")
    failing[0] = False
    retry(f)
    assert f.store.state()["status"] == "completed"
    assert counts["Q1"] == 1
    assert counts["Q6"] == (2 if failure == "decompose" else 1)
    assert counts["retrieval"] == (6 if failure == "decompose" else 7)
    assert all(read_preparation_manifest(f.store, "owner0")["stages"][key] == ref for key, ref in saved_refs.items())


@pytest.mark.parametrize("tamper", ["binding", "question", "object", "owner"])
def test_prepared_artifact_corruption_fails_before_answers(tmp_path, monkeypatch, tamper):
    f = Fixture(tmp_path, monkeypatch, count=2)
    f.approve()
    f.fail = ("owner0", "start")
    f.run()
    manifest = read_preparation_manifest(f.store, "owner0")
    if tamper == "binding":
        manifest["binding"] = "changed"
    elif tamper == "question":
        manifest["stages"]["evidence:start"] = manifest["stages"]["evidence:follow"]
    elif tamper == "owner":
        manifest["stages"]["evidence:start"] = read_preparation_manifest(f.store, "owner1")["stages"]["evidence:start"]
    else:
        f.store.objects.path(manifest["stages"]["evidence:start"]).write_text("{}")
    atomic_write_json(preparation_path(f.store, "owner0"), manifest)
    calls = list(f.calls)
    f.fail = None
    retry(f)
    assert f.store.state()["status"] == "failed"
    assert f.calls == calls
    if tamper != "binding":
        record = f.store.agent("owner0")
        assert record["failed_question_id"] == "start"
        assert record["last_progress"]["pipeline_stage"] == "retrieving"


def test_answer_loop_refuses_wrong_question_package(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    def misroute(inv, record, source, shared, deps):
        load = deps.load_prepared
        deps.load_prepared = lambda qid: load("follow")
        return execution.execute_question(inv, record, source, shared, deps)
    f.run(execute_task=misroute)
    assert f.store.state()["status"] == "failed"
    assert "misrouted" in f.store.agent("owner0")["error"]
    assert not f.calls


@pytest.mark.parametrize("mode", ["invalid", "truncated", "corrected"])
def test_bad_batches_never_publish_partial_questions(tmp_path, monkeypatch, mode):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    prompts = []
    original = f.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        class Client:
            last_response_package = {"finish_reason": "length" if mode == "truncated" else "stop"}
            def generate(self, text, **kwargs):
                prompts.append(text)
                qlist = json.JSONDecoder().raw_decode(text)[0]["requested_questions"]
                ids = qlist if mode == "corrected" and len(prompts) > 1 else qlist[:1]
                return json.dumps({"questions": {q["question_id"]: body("constraint") for q in ids}})
        deps.decomposition_client = Client()
        return deps
    f.dependencies = dependencies
    f.run()
    assert len(prompts) == {"invalid": 3, "truncated": 1, "corrected": 2}[mode]
    if mode == "corrected":
        assert "Correction required" in prompts[1]
        assert f.store.state()["status"] == "completed"
    else:
        assert f.store.state()["status"] == "failed"
        assert not f.calls
        assert read_preparation_manifest(f.store, "owner0")["stages"] == {}


def test_stage_ordering_and_card_copy():
    events = [
        dict(pipeline_stage="preparing", phase="decomposition", question_index=0, batch_index=0, batch_count=2, question_ids=["Q1", "Q2", "Q3", "Q4", "Q5"]),
        dict(pipeline_stage="preparing", phase="decomposition", question_index=5, batch_index=1, batch_count=2, question_ids=["Q6", "Q7", "Q8", "Q9", "Q10"]),
        dict(pipeline_stage="retrieving", phase="retrieval", question_index=9),
        dict(pipeline_stage="answering", phase="memory", question_index=0),
        dict(pipeline_stage="answering", phase="memory_summary", question_index=0),
        dict(pipeline_stage="answering", phase="answering", question_index=0),
        dict(pipeline_stage="answering", phase="saving", question_index=0),
    ]
    expected = ["Questions 1–5", "Questions 6–10", "Question 10 of 10", "Preparing context",
                "Summarizing earlier answers", "Writing answer", "Saving answer"]
    snapshot = {}
    for event, text in zip(events, expected):
        snapshot = reduce_progress(snapshot, event)
        assert snapshot == event
        assert reduce_progress(snapshot, event) == snapshot
        html = run_progress_view_html(compact_agent_view("<script>", 10, {"status": "running"}, snapshot))
        assert text in html and "<script>" not in html and "&lt;script&gt;" in html
    assert not accepts_progress(snapshot, events[2])
    assert reduce_progress(snapshot, {"phase": "unknown"}) == snapshot
    for status, text in [("completed", "10 answers saved"), ("failed", "Could not save"), ("cancelled", "Saved progress retained")]:
        view = compact_agent_view("A", 10, {"status": status}, snapshot)
        assert text in view.detail
    assert "Retry queued" in compact_agent_view("A", 10, {"status": "failed"}, snapshot, retry_queued=True).detail


def test_batch_preview_labels_keep_all_question_ids():
    snapshot = {"entries": [{"agent_id": "A", "role": "decomposition", "batch_index": 1,
                             "batch_count": 2, "question_ids": ["custom6", "custom7"], "question_id": None}]}
    view = merge_preview({}, {"snapshot": snapshot})
    assert "Batch 2/2 · custom6, custom7" in view["entries"][0]["label"]


@pytest.mark.parametrize("pipeline,phase", [("preparing", "decomposition"), ("retrieving", "retrieval")])
def test_retry_generation_resets_unsaved_preparation_phase(pipeline, phase):
    failed = dict(pipeline_stage=pipeline, phase="saving", question_index=0, batch_index=0, retry_generation=1)
    retrying = {**failed, "phase": phase, "retry_generation": 2}
    assert accepts_progress(failed, retrying)
    assert reduce_progress(failed, retrying) == retrying
    assert not accepts_progress(retrying, failed)
    assert not accepts_progress(failed, {**retrying, "retry_generation": 1})
    assert "Saving preparation" not in compact_agent_view("A", 5, {"status": "running"}, retrying).detail


@pytest.mark.parametrize("key", ["batch:0", "evidence:Q1"])
def test_failed_preparation_publication_retries_only_unsaved_work(tmp_path, monkeypatch, key):
    f = Fixture(tmp_path, monkeypatch, count=1, questions=questions(3))
    f.approve()
    original = Preparation.save
    failing = [True]
    def save(self, name, payload):
        if failing[0] and name == key:
            raise OSError("Injected preparation publication failure")
        return original(self, name, payload)
    monkeypatch.setattr(Preparation, "save", save)
    f.run()
    record = SurveyReader(f.store.directory).progress()["agents"]["owner0"]
    assert record["status"] == "failed"
    assert record["last_progress"]["phase"] == "saving"
    assert "Could not save" in compact_agent_view("A", 3, record, record["last_progress"]).detail
    assert not f.calls
    failing[0] = False
    retry(f)
    assert f.store.state()["status"] == "completed"
    decomposition_calls = [p for _, role, p in f.payloads if role == "decomposition"]
    assert len(decomposition_calls) == (2 if key == "batch:0" else 1)


def test_production_live_ui_transitions_and_retry_labels(tmp_path, monkeypatch):
    """Exercise the Streamlit adapter; browser grid delivery alone is stubbed."""
    import sys
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest
    # Streamlit installs its script as __main__. Restore pytest's entrypoint
    # afterwards so later multiprocessing-spawn tests do not rerun this UI.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    from pre_simulation.pathway_builder.survey import ui
    f = Fixture(tmp_path, monkeypatch, count=1, questions=questions(10))
    f.approve()
    f.run()
    base = SurveyReader(f.store.directory).progress()
    seen, current = [], {}
    snapshots = {
        "Preparing": dict(pipeline_stage="preparing", phase="decomposition", question_index=5,
                          batch_index=1, batch_count=2, question_ids=[f"Q{i}" for i in range(6, 11)]),
        "Retrieving": dict(pipeline_stage="retrieving", phase="retrieval", question_index=9),
        "Answering": dict(pipeline_stage="answering", phase="memory", question_index=0),
        "Summary": dict(pipeline_stage="answering", phase="memory_summary", question_index=2),
        "Saving": dict(pipeline_stage="answering", phase="saving", question_index=2),
    }
    def args(stage):
        view = copy.deepcopy(base)
        snapshot = snapshots.get(stage, snapshots["Saving"])
        if stage == "Preparation save failed":
            snapshot = {**snapshots["Preparing"], "phase": "saving"}
        status = "failed" if stage.endswith("failed") else "cancelled" if stage == "Cancelled" else "completed" if stage == "Completed" else "running"
        view["state"].update(status=status, phase="answering")
        record = view["agents"]["owner0"]
        previous = snapshots["Retrieving"] if stage == "Answering" else snapshot
        record.update(status=status, has_saved_stages=True,
                      last_progress={**previous, "retry_generation": record["retry_generation"]})
        view["state"]["progress"] = {"owner0": {**snapshot, "retry_generation": record["retry_generation"]}}
        current["view"] = view
        return f.projects, f.pid, f.sid, view
    def capture(**kwargs):
        seen.append(kwargs["slots"])
        return SimpleNamespace(retry=None)
    monkeypatch.setattr(ui, "_batch_test_args", args, raising=False)
    monkeypatch.setattr(ui, "read_survey_progress", lambda *a, **kw: current["view"])
    monkeypatch.setattr(ui, "read_survey_response_previews", lambda *a, **kw: {"agents": {"owner0": {}}})
    monkeypatch.setattr(ui, "render_survey_progress_grid", capture)
    app = AppTest.from_string('''
import streamlit as st
from pre_simulation.pathway_builder.survey import ui
stage = st.selectbox("Stage", ["Preparing", "Retrieving", "Answering", "Summary", "Saving",
                              "Preparation save failed", "Answer save failed", "Cancelled", "Completed"])
projects, pid, sid, view = ui._batch_test_args(stage)
st.session_state.pop(f"survey_live:{sid}", None)
ui.render_live(projects, pid, sid, view)
''').run(timeout=20)
    assert not app.exception and not app.error
    assert "Questions 6–10" in seen[-1][0]["progress_html"]
    for stage, text in [("Retrieving", "Question 10 of 10"), ("Answering", "Question 1 of 10"),
                        ("Summary", "Summarizing earlier answers"), ("Saving", "Saving answer"),
                        ("Preparation save failed", "Could not save"), ("Answer save failed", "Could not save"),
                        ("Cancelled", "Saved progress retained"), ("Completed", "10 answers saved")]:
        app.selectbox[0].set_value(stage).run(timeout=20)
        assert not app.exception and not app.error
        assert text in seen[-1][0]["progress_html"]
        if stage.endswith("failed"):
            expected = "Resumes unfinished question preparation." if stage.startswith("Preparation") else "Resumes saving the validated answer."
            assert seen[-1][0]["retry"]["resume_label"] == expected
