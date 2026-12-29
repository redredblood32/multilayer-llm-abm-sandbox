"""Prompt-only survey contracts, strict shared repair, and durable plan approval."""
import asyncio
import copy
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook, Workbook

from pre_simulation.shared.json_repair import repair_json_object, repair_json_value, JsonRepairError
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint
from pre_simulation.pathway_builder.survey import api, runner, prompts
from pre_simulation.pathway_builder.survey.contracts import (
    ENTRY_EXAMPLE, ENTRY_INPUT_SCHEMA, EXAMPLE_PLAN, MAX_SURVEY_QUESTIONS,
    PLANNER_INPUT_SCHEMA, PLANNER_SCHEMA, PROMPT_VERSION, validate_schema,
)
from pre_simulation.pathway_builder.survey.questions import ingest_survey, validate_questions, plan_survey
from pre_simulation.pathway_builder.survey.answers import parse_survey_result, survey_output_tool
from pre_simulation.pathway_builder.survey.json_io import call_json, diagnostic_scope, parse_json, OUTPUT_OPTIONS
from pre_simulation.pathway_builder.survey.results import survey_rows, export_csv
from pre_simulation.pathway_builder.survey.template import template_bytes
from pre_simulation.pathway_builder.agents import chat_agent as chat
from pre_simulation.pathway_builder.agents.decomposition_agent import DecompositionAgent
from pre_simulation.pathway_builder.llm.streaming import ResponseStream
from pre_simulation.pathway_builder.llm.llm_router_memory_pathway import _extract_chat_response_package
from test_pathway_survey import Harness, DESCRIPTOR, answer


class Client:
    def __init__(self, responses, mode="forced_tool", package=None):
        self.responses, self.calls = iter(responses), []
        self.structured_output_mode = mode
        self.last_response_package = package or {}

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def context():
    return {"prompt_contract_version": PROMPT_VERSION, "agent_id": "a1", "instructions": "Answer as this respondent."}


INHERITED = {"temperature": 0.3, "response_format": {"type": "json_object"}, "tools": [{}],
             "tool_choice": "required", "parallel_tool_calls": True}


@pytest.mark.parametrize("raw", [
    '{"a": [1, 2]}', '```json\n{"a": [1, 2]}\n```', 'Here is the result: {"a": [1, 2]} Thank you.',
    '{"a": [1, 2,],}', "{'a': [1, 2]}",
])
def test_strict_shared_repair_recovers_complete_payload(raw):
    assert repair_json_object(raw, strict=True) == {"a": [1, 2]}


@pytest.mark.parametrize("raw", [
    '{"a":1,"a":2}', "{'a':1,'a':2}", '```json\n{"a":1,"a":2}\n```',
    '{"a":1} {"a":2}', '{"outer": {"a":1}', '{"a": NaN}',
])
def test_strict_repair_rejects_lossy_or_ambiguous_payload(raw):
    with pytest.raises(JsonRepairError):
        repair_json_object(raw, strict=True)


def test_shared_legacy_defaults_unchanged_and_arrays_supported():
    assert repair_json_object('{"a":1,"a":2}') == {"a": 2}
    assert repair_json_value("['Yes', 'No',]", strict=True) == ["Yes", "No"]
    with pytest.raises(ValueError, match="empty_output"):
        parse_json("")


def test_template_round_trip_and_native_dropdown():
    data = template_bytes()
    source = ingest_survey(filename="survey.xlsx", content=data)
    assert source["questions"] == ENTRY_EXAMPLE
    book = load_workbook(io.BytesIO(data))
    assert book.worksheets[0].freeze_panes == "A2"
    assert any(d.type == "list" and "free,single,multi" in d.formula1 and "C2:C301" in str(d.sqref)
               for d in book.worksheets[0].data_validations.dataValidation)
    assert len(book.worksheets) == 2
    book.close()


def test_current_question_limit_matches_planner_schemas():
    rows = [{"question_id": f"Q{i}", "question": f"Question {i}?", "question_type": "free_text",
             "options": [], "min_selections": None, "max_selections": None}
            for i in range(1, MAX_SURVEY_QUESTIONS + 1)]
    assert len(validate_questions(rows)) == MAX_SURVEY_QUESTIONS
    with pytest.raises(ValueError, match=rf"between 1 and {MAX_SURVEY_QUESTIONS} questions"):
        validate_questions(rows + [{**rows[-1], "question_id": "overflow"}])
    assert PLANNER_SCHEMA["properties"]["questions"]["maxItems"] == MAX_SURVEY_QUESTIONS
    assert PLANNER_INPUT_SCHEMA["properties"]["questionnaire"]["maxItems"] == MAX_SURVEY_QUESTIONS
    assert ENTRY_INPUT_SCHEMA["properties"]["questionnaire"]["maxItems"] == MAX_SURVEY_QUESTIONS


@pytest.mark.parametrize("headers,row,expected", [
    (["question"], ["Why?"], "row 1: missing columns.*type"),
    (["question", "question_type"], ["Why?", None], "row 2: Q1: question_type is required"),
    (["question", "question_type"], ["Why?", "closed"], "row 2: Q1: question_type is required"),
    (["question", "question_type"], ["=A1", "free_text"], "row 2: use literal values"),
    (["question", "question_type", "question_type"], ["Why?", "free_text", "free_text"], "duplicate headers"),
    (["question", "question_type", "scale"], ["Why?", "free_text", "yes"], "unknown columns: scale"),
])
@pytest.mark.parametrize("extension", ["xlsx", "csv"])
def test_import_errors_identify_row(headers, row, expected, extension):
    stream = io.BytesIO()
    if extension == "xlsx":
        book = Workbook()
        book.active.append(headers)
        book.active.append(row)
        book.save(stream)
        data = stream.getvalue()
    else:
        text = io.StringIO()
        csv.writer(text).writerows([headers, row])
        data = text.getvalue().encode()
    with pytest.raises(ValueError, match=expected):
        ingest_survey(filename="survey." + extension, content=data)


def test_text_shared_scale_scoping_and_explicit_open_override():
    source = ingest_survey('''Section Trust
question_type: single_choice
options: ["Disagree", "Agree"]
Q1. Most people keep promises.
Q2. Most people tell the truth.
Q3. [free_text] Why?
Section Teamwork
question_type: multi_select
options: ["Honesty", "Reliability", "Creativity"]
max_selections: 2
Q4. Which qualities matter?
''')
    qs = source["questions"]
    assert [q["question_type"] for q in qs] == ["single_choice", "single_choice", "free_text", "multi_select"]
    assert qs[0]["options"] == qs[1]["options"] and qs[2]["options"] == []
    assert qs[3]["max_selections"] == 2
    assert "Teamwork" in source["question_contexts"]["Q4"]
    with pytest.raises(ValueError, match="question_type is required"):
        ingest_survey('Section Trust\nquestion_type: single_choice\noptions: ["Yes", "No"]\nQ1. Agree?\nSection New\nQ2. Why?')


def test_json_input_and_option_cells_use_repair_without_type_inference():
    source = ingest_survey("```json\n{'questions': [{'question':'Agree?', 'question_type':'single_choice', 'options':['Yes','No'],}],}\n```")
    assert source["questions"][0]["min_selections"] == 1
    q = validate_questions([{"question": "Agree?", "question_type": "single_choice", "options": "['Yes','No',]"}])[0]
    assert q["options"][0] == {"id": "O1", "label": "Yes"}
    with pytest.raises(ValueError, match="question_type is required"):
        validate_questions([{"question": "Agree?", "options": ["Yes", "No"]}])


@pytest.mark.parametrize("overrides", [
    {"question_type": "free_text"}, {"min_selections": 0}, {"max_selections": 4},
    {"min_selections": 3, "max_selections": 2}, {"min_selections": True}, {"extra": 1},
])
def test_invalid_question_contract(overrides):
    q = {**EXAMPLE_PLAN["questions"][2], **overrides}
    with pytest.raises(ValueError):
        validate_questions([q])


def test_planner_schema_examples_repair_and_plain_request():
    source = {"questions": copy.deepcopy(EXAMPLE_PLAN["questions"]), "instructions": "ACTUAL INSTRUCTIONS",
              "prompt_contract_version": PROMPT_VERSION}
    client = Client(["```json\n" + json.dumps(EXAMPLE_PLAN) + "\n```"])
    plan = plan_survey(source, client, INHERITED)
    assert plan["questions"] == EXAMPLE_PLAN["questions"]
    prompt, kw = client.calls[0]
    assert '"oneOf"' in prompt and "Worked example input" in prompt
    assert all(kind in prompt for kind in ("free_text", "single_choice", "multi_select"))
    assert "selected_option_ids" in kw["system_message"] and "answer_text" in kw["system_message"]
    assert not OUTPUT_OPTIONS.intersection(kw["request_kwargs"])
    assert kw["request_kwargs"]["temperature"] == 0.3
    assert "respondent_profile" not in prompt


@pytest.mark.parametrize("change", ["omit", "wording", "type", "option", "example"])
def test_planner_cannot_modify_source_or_copy_examples(change):
    expected = copy.deepcopy(EXAMPLE_PLAN)
    expected["questions"][0]["question"] = "An actual question, distinct from the example?"
    altered = copy.deepcopy(expected)
    if change == "omit": altered["questions"].pop()
    if change == "wording": altered["questions"][0]["question"] = "Different wording"
    if change == "type": altered["questions"][0] = copy.deepcopy(EXAMPLE_PLAN["questions"][1])
    if change == "option": altered["questions"][1]["options"][0]["label"] = "Invented option"
    if change == "example": altered = EXAMPLE_PLAN
    client = Client([json.dumps(altered), json.dumps(altered)])
    with pytest.raises(ValueError):
        plan_survey({**expected, "prompt_contract_version": PROMPT_VERSION}, client)
    assert len(client.calls) == 2 and "Required correction" in client.calls[1][0]


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("mode", ["prompt_json", "json_object", "forced_tool"])
def test_responder_repairs_and_routes_each_type_without_call_schema(index, mode):
    q = copy.deepcopy(EXAMPLE_PLAN["questions"][index])
    output = answer(q, answer_text="My own explanation" if index == 0 else "",
                    selected_option_ids=[] if index == 0 else [q["options"][0]["id"]])
    client = Client(["```json\n" + json.dumps(output) + "\n```"], mode)
    result = chat.chat_agent_detailed([], "unused", [], [], client, request_kwargs=INHERITED,
                                     survey_question=q, survey_context=context())
    assert result.valid and len(client.calls) == 1
    assert result.survey_answer["selected_option_ids"] == output["selected_option_ids"]
    prompt, kwargs = client.calls[0]
    assert "Input JSON schema" in prompt and "Required output JSON schema" in prompt
    assert prompt.count(q["question"]) == 1
    assert not OUTPUT_OPTIONS.intersection(kwargs["request_kwargs"])


@pytest.mark.parametrize("change", [
    {"selected_option_ids": ["BAD"]}, {"selected_option_ids": ["H", "H"]},
    {"selected_option_ids": ["H", "R", "C"]}, {"answer_text": "Honesty"}, {"selected_option_ids": []},
])
def test_closed_responder_rejects_invalid_selected_values(change):
    q = EXAMPLE_PLAN["questions"][2]
    output = answer(q, selected_option_ids=["H"], **{k: v for k, v in change.items() if k != "selected_option_ids"})
    output.update(change)
    with pytest.raises(chat.ChatValidationError):
        parse_survey_result(json.dumps(output), q, set(), {}, set())


def test_decomposition_and_summary_prompts_and_strict_validation():
    q = EXAMPLE_PLAN["questions"][0]
    client = Client(['```json\n{"profile_fields":[],"queries":[]}\n```'])
    result = DecompositionAgent(client, None, request_kwargs=INHERITED).decompose(
        task="question", profile_domains=["income"], profile_values={"income": "low"},
        survey_context=context(), survey_question=q, survey_memory={})
    assert result.queries == []
    summary = {"operational_summary": {key: [] for key in chat.CHAT_MEMORY_SUMMARY_FIELDS}, "retained_interactions": []}
    summary["operational_summary"][chat.CHAT_MEMORY_SUMMARY_FIELDS[0]] = ["A scoped historical statement."]
    memory_client = Client(["```json\n" + json.dumps(summary) + "\n```"])
    result = chat._run_chat_memory_compaction(memory_client, {}, [], [], INHERITED, survey_context=context())
    assert result[chat.CHAT_MEMORY_SUMMARY_FIELDS[0]]
    for prompt, kwargs in client.calls + memory_client.calls:
        assert "Input JSON schema" in prompt and "Required output JSON schema" in prompt and "Structural example" in prompt
        assert not OUTPUT_OPTIONS.intersection(kwargs["request_kwargs"])


def test_repair_then_one_correction_with_total_three_call_budget():
    client = Client([RuntimeError("HTTP 429"), "{}", '{"questions":' + json.dumps(EXAMPLE_PLAN["questions"]) + '}'])
    events = []
    with diagnostic_scope(events.append):
        result = call_json(client, "SCHEMA", system_message="Plan", request_kwargs=INHERITED,
                           validate=lambda data: (validate_schema(data, PLANNER_SCHEMA), data)[1], stage="planner")
    assert result == EXAMPLE_PLAN and len(client.calls) == 3
    assert sum("Required correction" in prompt for prompt, _ in client.calls) == 1
    assert any(e.get("category") == "schema_violation" for e in events)
    assert any(e.get("repair_outcome") == "direct" for e in events)
    empty = Client(["", ""])
    with pytest.raises(ValueError, match="empty_output"):
        call_json(empty, "SCHEMA", system_message="Plan", request_kwargs={}, validate=lambda x: x, stage="planner")
    assert len(empty.calls) == 2


def test_finish_reason_retained_and_truncation_not_repaired_into_answer():
    decoder = ResponseStream(ollama=False, on_text_delta=lambda text: None)
    decoder.line('data: ' + json.dumps({"choices": [{"delta": {"content": '{"a":1}'}, "finish_reason": "length"}]}))
    decoder.line('')
    decoder.line('data: [DONE]')
    decoder.line('')
    package = _extract_chat_response_package(decoder.result())
    assert package["finish_reason"] == "length"
    client = Client(['{"a":1}'], package=package)
    with pytest.raises(ValueError, match="truncation"):
        call_json(client, "schema", system_message="", request_kwargs={}, validate=lambda x: x, stage="responder")
    assert len(client.calls) == 1


def prepared_run(tmp_path, monkeypatch, n=3, concurrency=2):
    # Exercise saved v3 execution semantics, not the newly prepared native harness.
    monkeypatch.setattr(api, "HARNESS_VERSION", None)
    projects = PreSimulationProjectStore(tmp_path / "projects")
    pid = projects.ensure_default_project().project_id
    launches = []
    monkeypatch.setattr(api, "launch_detached_worker", lambda **kw: (launches.append(kw), SimpleNamespace(pid=99999999))[1])
    questions = [dict(EXAMPLE_PLAN["questions"][0], question_id=f"Q{i}", question=f"Question {i}?") for i in range(1, 4)]
    args = dict(project_id=pid, completed_run_id="run_1", survey={"questions": questions, "instructions": "", "text": ""},
                agent_ids=[f"a{i}" for i in range(n)], load_profile=lambda aid: {"profile": {"income": aid}, "variable_names": ["income"], "pathways": []},
                agent_count=n, concurrency=concurrency, planner_descriptor=DESCRIPTOR, decomposition_descriptor=DESCRIPTOR,
                chat_descriptor=DESCRIPTOR, embedding_settings={})
    sim_id = api.prepare_survey(projects, **args)
    store = api.get_store(projects, pid, sim_id)
    planner_client = Client([json.dumps({"questions": questions})])
    monkeypatch.setattr(runner, "_build_client", lambda descriptor: planner_client)
    harness = Harness(monkeypatch, store, {})
    def run():
        payload = runner.read_json_object(store.attempt_dir() / "input.json")
        asyncio.run(runner.SurveyRuntime(store, payload, dependency_factory=harness.dependencies).run())
    return projects, pid, sim_id, store, harness, run, launches, planner_client


@pytest.mark.parametrize("concurrency", [1, 10])
def test_review_approval_concurrency_and_resume(tmp_path, monkeypatch, concurrency):
    projects, pid, sid, store, harness, run, launches, planner = prepared_run(tmp_path, monkeypatch, n=10, concurrency=concurrency)
    run()
    assert store.state()["status"] == "awaiting_review" and not harness.calls
    assert all(store.agent(f"a{i}") is None for i in range(10))
    assert api.read_survey_view(projects, pid, sid)["state"]["status"] == "awaiting_review"
    fingerprint = store.state()["plan_fingerprint"]
    with pytest.raises(ValueError, match="changed"):
        api.approve_survey(projects, pid, sid, "stale")
    aid = api.approve_survey(projects, pid, sid, fingerprint)
    assert api.approve_survey(projects, pid, sid, fingerprint) == aid
    assert len(launches) == 2
    harness.fail = ("a0", "Q2")
    run()
    assert store.state()["status"] == "failed"
    assert store.agent("a0")["conversation"]["active_plan"]["current_task_index"] == 1
    statuses = {row["question_id"]: row["answer_status"] for row in survey_rows(store.view()) if row["agent_id"] == "a0"}
    assert statuses == {"Q1": "answered", "Q2": "failed", "Q3": "not_attempted"}
    harness.fail = None
    api.retry_survey(projects, pid, sid, store.state()["attempt_id"])
    run()
    assert store.state()["status"] == "completed"
    assert (harness.peak == 1 if concurrency == 1 else 1 < harness.peak <= concurrency)
    assert len(planner.calls) == 1
    assert harness.calls.count(("a0", "Q1")) == 1
    assert len(store.agent("a0")["conversation"]["interaction_nodes"]) == 3
    for aid, ctx in harness.contexts:
        assert all(f"a{i}:Q1" not in ctx for i in range(10) if f"a{i}" != aid)


def test_cancel_review_and_tampered_plan(tmp_path, monkeypatch):
    projects, pid, sid, store, harness, run, _, _ = prepared_run(tmp_path, monkeypatch)
    run()
    state = store.state()
    api.cancel_survey(projects, pid, sid, state["attempt_id"])
    assert store.state()["status"] == "cancelled" and not harness.calls
    api.retry_survey(projects, pid, sid, state["attempt_id"])
    run()
    assert store.state()["status"] == "awaiting_review"
    plan = store.plan()
    plan["questions"][0]["question"] = "Changed behind the review"
    atomic_write_json(store.directory / "plan.json", plan)
    with pytest.raises(ValueError, match="fingerprint"):
        api.approve_survey(projects, pid, sid, state["plan_fingerprint"])


def test_repaired_disk_read_preserves_fingerprint_check(tmp_path, monkeypatch):
    _, _, _, store, _, _, _, _ = prepared_run(tmp_path, monkeypatch)
    original = store.input()
    (store.directory / "input.json").write_text('```json\n' + json.dumps(original) + '\n```')
    assert store.input() == original
    original["concurrency"] += 1
    atomic_write_json(store.directory / "input.json", original)
    with pytest.raises(ValueError, match="fingerprint"):
        store.input()


def test_xlsx_rows_can_use_explicit_shared_scale_without_inferred_type():
    book = Workbook()
    book.active.append(["question_id", "question", "question_type", "options"])
    book.active.append(["Q1", "Agree?", "single_choice", None])
    book.active.append(["Q2", "Why?", "free_text", None])
    stream = io.BytesIO()
    book.save(stream)
    source = ingest_survey('options: ["Disagree", "Agree"]', filename="survey.xlsx", content=stream.getvalue())
    assert len(source["questions"][0]["options"]) == 2
    assert source["questions"][1]["options"] == []


def test_run_cancel_discards_uncommitted_answer_after_approval(tmp_path, monkeypatch):
    projects, pid, sid, store, harness, run, _, _ = prepared_run(tmp_path, monkeypatch, n=1, concurrency=1)
    run()
    api.approve_survey(projects, pid, sid, store.state()["plan_fingerprint"])
    harness.cancel = True
    run()
    assert store.state()["status"] == "cancelled"
    assert not store.agent("a0")["conversation"]["interaction_nodes"]


def test_closed_values_export_separately_from_narrative():
    q = EXAMPLE_PLAN["questions"][1]
    survey_answer = {"question_id": "Q2", "answer_status": "answered", "selected_option_ids": ["A"], "answer_text": ""}
    view = {"state": {"sim_id": "sim_test", "status": "completed"}, "plan": {"questions": [q]},
            "request": {"agents": [{"agent_id": "a1", "pathways": []}]},
            "agents": {"a1": {"status": "completed", "conversation": {"interaction_nodes": [
                {"survey_answer": survey_answer, "response_text": "A long narrative explanation."}]}}}}
    row = survey_rows(view)[0]
    assert row["answer"] == ["Agree"] and row["selected_option_ids"] == ["A"] and row["answer_text"] == ""
    exported = next(csv.DictReader(io.StringIO(export_csv(view).decode("utf-8-sig"))))
    assert exported["question_type"] == "single_choice"
    assert json.loads(exported["selected_option_labels"]) == ["Agree"]
    assert "narrative" not in exported["answer"]


def test_review_ui_shows_contracts_and_submits_exact_fingerprint(tmp_path):
    from streamlit.testing.v1 import AppTest
    script = tmp_path / "review_app.py"
    script.write_text('''import streamlit as st
from pre_simulation.pathway_builder.survey import ui
from pre_simulation.pathway_builder.survey.contracts import EXAMPLE_PLAN
def approve(*args):
    st.session_state["approved"] = args[-1]
ui.approve_survey = approve
view = {"state": {"plan_fingerprint": "reviewed-fingerprint", "attempt_id": "attempt_1"}, "plan": EXAMPLE_PLAN}
ui.render_plan_review(None, "project_1", "sim_1", view)
''')
    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    frame = app.dataframe[0].value
    assert frame["Type"].tolist() == ["Open", "Closed — select one", "Closed — select multiple"]
    assert "D: Disagree" in frame.iloc[1]["Allowed options"]
    app.button(key="survey_approve:sim_1").click().run()
    assert not app.exception and app.session_state["approved"] == "reviewed-fingerprint"
