"""Author-facing entry -> planner -> reviewed execution contract integration."""
import asyncio
import copy
import csv
import io
import json
from types import SimpleNamespace

import pytest
from openpyxl import Workbook, load_workbook

from pre_simulation.pathway_builder.survey import api, runner, prompts
from pre_simulation.pathway_builder.survey.contracts import (
    ENTRY_EXAMPLE, ENTRY_EXAMPLE_PLAN, ENTRY_VERSION, ENTRY_PLANNER_VERSION,
    ENTRY_INPUT_SCHEMA, MAX_SURVEY_QUESTIONS, PLANNER_SCHEMA, PROMPT_VERSION,
    answer_example,
)
from pre_simulation.pathway_builder.survey.entry import normalize_entry, split_options
from pre_simulation.pathway_builder.survey.questions import ingest_survey, plan_survey
from pre_simulation.pathway_builder.survey.answers import parse_survey_result, survey_output_tool
from pre_simulation.pathway_builder.survey.template import template_bytes
from pre_simulation.pathway_builder.survey.results import export_csv
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from test_pathway_survey_v3 import Client, INHERITED, OUTPUT_OPTIONS
from test_pathway_survey import DESCRIPTOR, Harness


HEADERS = ["question_id", "question", "type", "options"]


def upload(rows, extension="csv", instructions="", headers=HEADERS):
    if extension == "xlsx":
        book, stream = Workbook(), io.BytesIO()
        book.active.title = "Questions"
        for row in [headers, *rows]:
            book.active.append(row)
        book.save(stream)
        content = stream.getvalue()
    else:
        stream = io.StringIO()
        csv.writer(stream).writerows([headers, *rows])
        content = stream.getvalue().encode()
    return ingest_survey(instructions, filename="survey." + extension, content=content)


def multi(question="Select qualities.", options="Honesty/Reliability/Creativity"):
    return {"question_id": "Q1", "question": question, "type": "multi", "options": options}


def test_workbook_csv_and_text_equivalence_and_native_dropdown():
    sources = [ingest_survey(filename="survey.xlsx", content=template_bytes()),
               upload([list(row.values()) for row in ENTRY_EXAMPLE]),
               ingest_survey("\n\n".join(f"{r['question_id']}: {r['question']}\ntype: {r['type']}\noptions: {r['options']}" for r in ENTRY_EXAMPLE))]
    for source in sources:
        assert source["questions"] == ENTRY_EXAMPLE
        assert source["entry_contract_version"] == ENTRY_VERSION
        assert source["planner_contract_version"] == ENTRY_PLANNER_VERSION
        assert normalize_entry(source["questions"]) == ENTRY_EXAMPLE_PLAN["questions"]
    book = load_workbook(io.BytesIO(template_bytes()))
    assert [c.value for c in book.active[1]] == HEADERS
    assert book.active.freeze_panes == "A2"
    assert any(d.formula1 == '"free,single,multi"' and str(d.sqref) == "C2:C301"
               for d in book.active.data_validations.dataValidation)
    instructions = " ".join(str(c.value or "") for row in book["Instructions"] for c in row)
    assert "Maximum 300." in instructions
    assert "\\/" in instructions and "\\\\" in instructions
    assert "exactly two" in instructions and "at least two" in instructions
    book.close()


def test_entry_question_limit_matches_contract():
    rows = [{"question_id": f"Q{i}", "question": f"Question {i}?", "type": "free", "options": ""}
            for i in range(1, MAX_SURVEY_QUESTIONS + 1)]
    assert len(normalize_entry(rows)) == MAX_SURVEY_QUESTIONS
    with pytest.raises(ValueError, match=rf"between 1 and {MAX_SURVEY_QUESTIONS} questions"):
        normalize_entry(rows + [{"question_id": "overflow", "question": "Too many?",
                                 "type": "free", "options": ""}])


@pytest.mark.parametrize("value,labels", [
    (" Yes / No ", ["Yes", "No"]),
    (r"Yes\/No preference/Other", ["Yes/No preference", "Other"]),
    (r"C:\\Temp/Other", ["C:\\Temp", "Other"]),
    (r"https:\/\/example.org\/x\/y/Neither", ["https://example.org/x/y", "Neither"]),
    (r"A\\/B", ["A\\", "B"]),
    ('"Yes"/No', ['"Yes"', 'No']),
])
def test_slash_syntax(value, labels):
    assert split_options(value) == [{"id": f"O{i}", "label": label} for i, label in enumerate(labels, 1)]


@pytest.mark.parametrize("value", ["", " ", "/Yes", "Yes/", "Yes//No", "Yes/ Yes ", "A\\", r"A\B/C"])
def test_invalid_options(value):
    with pytest.raises(ValueError, match="options"):
        split_options(value)


@pytest.mark.parametrize("extension", ["xlsx", "csv"])
@pytest.mark.parametrize("row,error", [
    (["", "Why?", "free", ""], "question_id"),
    (["Q1", "", "free", ""], "question"),
    (["Q1", "Why?", "", ""], "type"),
    (["Q1", "Why?", "closed", "Yes/No"], "type"),
    (["Q1", "Why?", "free", "Yes"], "options"),
    (["Q1", "Which?", "single", ""], "options"),
    (["Q1", "Which?", "multi", "Yes//No"], "options"),
    (["Q1", "Which?", "multi", "Yes/ Yes"], "duplicate option"),
    (["Q1", "=A1", "free", ""], "question contains a formula"),
    (["Q1", "Why?", "single", "=A1"], "options contains a formula"),
    (["Q1", "Select up to five.", "multi", "A/B"], "selection limits"),
])
def test_actionable_row_errors(extension, row, error):
    with pytest.raises(ValueError, match=f"row 2:.*{error}"):
        upload([row], extension)


def test_duplicate_ids_headers_and_missing_headers():
    with pytest.raises(ValueError, match="row 3:.*question_id duplicates row 2"):
        upload([["Q1", "Why?", "free", ""], ["Q1", "Why else?", "free", ""]])
    with pytest.raises(ValueError, match="row 1: duplicate headers"):
        upload([], headers=["question_id", "question", "type", "type"])
    with pytest.raises(ValueError, match="row 1: missing columns.*type"):
        upload([], headers=["question_id", "question", "options"])


@pytest.mark.parametrize("wording,bounds", [
    ("Select up to two qualities.", (1, 2)), ("Select exactly two qualities.", (2, 2)),
    ("Select at least two qualities.", (2, 3)), ("Choose between two and three.", (2, 3)),
    ("Pick no more than 2.", (1, 2)), ("Select at least two and at most three.", (2, 3)),
    ("Pick 2 qualities.", (2, 2)), ("Select one or more qualities.", (1, 3)),
    ("Choose the two most important qualities.", (2, 2)),
    ("Which qualities matter? (up to two)", (1, 2)),
    ("Select at least two qualities and at most three.", (2, 3)),
    ("Choose all that apply.", (1, 3)), ("Which qualities do you value?", (1, 3)),
    ("Select qualities you valued at least two years ago.", (1, 3)),
])
def test_explicit_and_default_limits(wording, bounds):
    question = normalize_entry([multi(wording)])[0]
    assert (question["min_selections"], question["max_selections"]) == bounds


@pytest.mark.parametrize("wording", [
    "Select up to four qualities.", "Select zero qualities.", "Select a few qualities.",
    "Select two or three qualities.", "Select at least three and at most two.",
    "If employed, select up to two qualities.", "Select exactly 1.5 qualities.",
    "Select between three and two.", "Select up to two. Select up to three.",
    "Select -1 qualities.", "Select up to -two qualities.", "Select 2-3 qualities.",
    "Select at least two qualities and at most one.", "Select few qualities.",
])
def test_ambiguous_conflicting_or_impossible_limits_fail_before_planning(wording):
    with pytest.raises(ValueError, match="selection limits"):
        normalize_entry([multi(wording)])


def test_scoped_instructions_and_text_sections():
    rows = [multi(), dict(multi(), question_id="Q2")]
    normalized = normalize_entry(rows, "For Q1: select up to two.")
    assert [q["max_selections"] for q in normalized] == [2, 3]
    with pytest.raises(ValueError, match="conflict"):
        normalize_entry([multi("Select up to two.")], "Select up to three.")
    with pytest.raises(ValueError, match="unknown or ambiguous question scope"):
        normalize_entry(rows, "For Q99: select up to two.")
    with pytest.raises(ValueError, match="ambiguous question scope"):
        normalize_entry(rows, "For Q1 select up to two.")
    source = ingest_survey("""Select at least one.
Section First
Select up to two.
Q1: Which qualities matter?
type: multi
options: A/B/C
Section Second
Q2: Which qualities matter elsewhere?
type: multi
options: A/B/C
""")
    normalized = normalize_entry(source["questions"], contexts=source["question_contexts"])
    assert [q["max_selections"] for q in normalized] == [2, 3]
    assert all("Select at least one." in c for c in source["question_contexts"].values())
    with pytest.raises(ValueError, match="row 3:.*conflict"):
        upload([list(row.values()) for row in [multi(), dict(multi("Select up to two."), question_id="Q2")]],
               instructions="For Q2: select up to three.")


def test_raw_entry_planner_prompt_examples_and_prompt_only_call():
    source = upload([list(row.values()) for row in ENTRY_EXAMPLE])
    client = Client(["```json\n" + json.dumps(ENTRY_EXAMPLE_PLAN) + "\n```"])
    plan = plan_survey(source, client, INHERITED)
    assert plan["questions"] == ENTRY_EXAMPLE_PLAN["questions"]
    assert plan["planner_contract_version"] == ENTRY_PLANNER_VERSION
    prompt, kwargs = client.calls[0]
    payload, _ = json.JSONDecoder().raw_decode(prompt)
    assert payload["questionnaire"] == ENTRY_EXAMPLE
    for schema in (ENTRY_INPUT_SCHEMA, PLANNER_SCHEMA, ENTRY_EXAMPLE_PLAN):
        assert json.dumps(schema, ensure_ascii=False, indent=2) in prompt
    for phrase in ("selected_option_ids", "answer_text", "up to two", "exactly two", "at least two", r"\/", r"\\"):
        assert phrase in prompt
    assert not OUTPUT_OPTIONS.intersection(kwargs["request_kwargs"])
    assert "normalization has already" not in kwargs["system_message"]
    assert source["questions"] == ENTRY_EXAMPLE  # frozen raw rows were not replaced


@pytest.mark.parametrize("change", ["type", "label", "id", "order", "wording", "bounds", "omit", "extra", "example"])
def test_planner_rejects_unpermitted_transformations_then_corrects(change):
    rows = copy.deepcopy(ENTRY_EXAMPLE)
    rows[0]["question"] = "ACTUAL question?"
    source = upload([list(row.values()) for row in rows])
    expected = {"questions": normalize_entry(rows)}
    altered = copy.deepcopy(expected)
    if change == "type": altered["questions"][1]["question_type"] = "multi_select"
    if change == "label": altered["questions"][1]["options"][0]["label"] = "Invented"
    if change == "id": altered["questions"][1]["options"][0]["id"] = "X"
    if change == "order": altered["questions"].reverse()
    if change == "wording": altered["questions"][0]["question"] = "Changed wording?"
    if change == "bounds": altered["questions"][2]["max_selections"] = 3
    if change == "omit": altered["questions"].pop()
    if change == "extra": altered["questions"][0]["extra"] = "unexpected"
    if change == "example": altered = ENTRY_EXAMPLE_PLAN
    client = Client([json.dumps(altered), json.dumps(expected)])
    assert plan_survey(source, client)["questions"] == expected["questions"]
    assert len(client.calls) == 2
    assert "Required output JSON schema" in client.calls[1][0]


@pytest.mark.parametrize("index", range(3))
def test_normalized_questions_route_to_existing_responder_contract(index):
    q = normalize_entry(ENTRY_EXAMPLE)[index]
    result = answer_example(q)
    parsed = parse_survey_result(json.dumps(result), q, set(), {}, set())
    assert parsed.survey_answer["selected_option_ids"] == result["selected_option_ids"]
    schema = survey_output_tool(q)["function"]["parameters"]
    prompt = prompts.responder_prompt(q, {"prompt_contract_version": PROMPT_VERSION, "agent_id": "a"}, {}, [], [], survey_output_tool(q), False)
    assert json.dumps(schema, ensure_ascii=False, indent=2) in prompt
    if index:
        assert result["answer_text"] == "" and result["selected_option_ids"] == ["O1"]
    else:
        assert result["answer_text"] and result["selected_option_ids"] == []


def test_repaired_simple_json_and_legacy_structured_input():
    simple = ingest_survey("```json\n{'questions': [{'question_id':'Q1', 'question':'Which?', 'type':'single', 'options':'Yes/No',}],}\n```")
    assert simple["questions"][0]["options"] == "Yes/No"
    old = ingest_survey("""{'questions':[{'question_id':'Q1','question':'Which?', 'question_type':'single_choice', 'options':[{'id':'Y','label':'Yes/No'},{'id':'N','label':'Other'}]}]}""")
    assert "entry_contract_version" not in old
    assert old["questions"][0]["options"][0] == {"id": "Y", "label": "Yes/No"}
    client = Client([json.dumps({"questions": old["questions"]})])
    assert plan_survey(old, client)["questions"] == old["questions"]


def test_durable_entry_review_reload_approval_and_export(tmp_path, monkeypatch):
    # Preserve the pre-native entry/review execution fixture as a compatibility test.
    monkeypatch.setattr(api, "HARNESS_VERSION", None)
    import test_pathway_survey as legacy_harness
    original_answer = legacy_harness.answer
    def routed_answer(q, **kwargs):
        if q["question_type"] != "free_text":
            kwargs["answer_text"] = ""
        return original_answer(q, **kwargs)
    monkeypatch.setattr(legacy_harness, "answer", routed_answer)
    projects = PreSimulationProjectStore(tmp_path / "projects")
    pid = projects.ensure_default_project().project_id
    launches = []
    monkeypatch.setattr(api, "launch_detached_worker", lambda **kw: (launches.append(kw), SimpleNamespace(pid=99999999))[1])
    raw = upload([list(row.values()) for row in ENTRY_EXAMPLE])
    sid = api.prepare_survey(projects, project_id=pid, completed_run_id="run_1", survey=raw,
        agent_ids=["a0"], load_profile=lambda aid: {"profile": {"income": 1}, "variable_names": ["income"], "pathways": []},
        agent_count=1, concurrency=1, planner_descriptor=DESCRIPTOR, decomposition_descriptor=DESCRIPTOR,
        chat_descriptor=DESCRIPTOR, embedding_settings={})
    store = api.get_store(projects, pid, sid)
    assert store.input()["survey"]["questions"] == ENTRY_EXAMPLE
    client = Client([json.dumps(ENTRY_EXAMPLE_PLAN)])
    monkeypatch.setattr(runner, "_build_client", lambda descriptor: client)
    harness = Harness(monkeypatch, store, {})
    def run():
        payload = runner.read_json_object(store.attempt_dir() / "input.json")
        asyncio.run(runner.SurveyRuntime(store, payload, dependency_factory=harness.dependencies).run())
    run()
    assert store.state()["status"] == "awaiting_review" and not harness.calls
    assert api.read_survey_view(projects, pid, sid)["plan"]["questions"] == ENTRY_EXAMPLE_PLAN["questions"]
    fingerprint = json_fingerprint(store.plan())
    api.approve_survey(projects, pid, sid, fingerprint)
    api.approve_survey(projects, pid, sid, fingerprint)
    assert len(launches) == 2
    run()
    assert store.state()["status"] == "completed" and len(client.calls) == 1
    rows = list(csv.DictReader(io.StringIO(export_csv(store.view()).decode("utf-8-sig"))))
    assert [r["question_type"] for r in rows] == ["free_text", "single_choice", "multi_select"]
    assert json.loads(rows[1]["selected_option_labels"]) == ["Disagree"]
    assert rows[1]["answer_text"] == ""
