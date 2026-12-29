"""Population results and workbook comparisons of matched respondents."""
import csv
import io
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook

from pre_simulation.pathway_builder.survey.harness.profile_only import MODES, respondent_sources
from pre_simulation.pathway_builder.survey.read_model import table_rows
from pre_simulation.pathway_builder.survey.reader import SurveyReader
from pre_simulation.pathway_builder.survey.results import export_csv, question_results

# Captured with the previous result projection on the single-agent fixture below.
OLD_COLUMNS = ["sim_id", "agent_id", "question_id", "question", "answer_status", "answer",
               "question_type", "selected_option_ids", "selected_option_labels", "answer_text", "error",
               "used_profile_values", "used_pathways", "evidence_chain"]
FACT = {"fact_id": "V1", "domain": "income", "value": 400}
PATH = {"group_size": 2, "kind": "edge", "label": "income <-> saving",
        "reasoning": "Income supports saving.", "variables": ["income", "saving"]}
LEGACY_ROW = {"sim_id": "sim_test", "agent_id": "017", "question_id": "q1", "question": "Save?",
              "answer_status": "answered", "answer": ["Yes"], "question_type": "single_choice",
              "selected_option_ids": ["y"], "selected_option_labels": ["Yes"], "answer_text": "", "error": None,
              "used_profile_values": [FACT], "used_pathways": [{**PATH, "pid": 1, "source_item_index": 0,
                                                               "mechanism_index": 0}], "evidence_chain": ["V1", "P1"]}


def saved_view(mode, ids=("017", "042", "099")):
    questions = [{"question_id": "q1", "question": "Save?", "question_type": "single_choice",
                  "options": [{"id": "y", "label": "Yes"}, {"id": "n", "label": "No"}]},
                 {"question_id": "q2", "question": "Why?", "question_type": "free_text", "options": []}]
    sources, records = [], {}
    for aid in ids:
        original = {"agent_id": aid, "profile": {"income": 400, "saving": True}, "variable_names": ["income", "saving"],
                    "pathways": [{"kind": "edge", "source_var": "income", "target_var": "saving",
                                  "mechanism": "Income supports saving."}]}
        for source in respondent_sources(original, MODES[mode]):
            sources.append(source)
            profile_only = source.get("harness_variant") == "profile_only"
            if profile_only and aid == "099":
                records[source["agent_id"]] = {"status": "failed", "error": "Stopped before first answer."}
                continue
            evidence = ["V1"] if profile_only else ["V1", "P1"]
            choice = "n" if profile_only and aid == "042" else "y"
            records[source["agent_id"]] = {"status": "completed", "conversation": {"interaction_nodes": [
                {"survey_answer": {"question_id": q["question_id"], "answer_status": "answered",
                                   "selected_option_ids": [choice] if q["question_id"] == "q1" else [],
                                   "answer_text": "" if q["question_id"] == "q1" else "Same text."},
                 "evidence_chain": evidence, "selected_profile_facts": [FACT]} for q in questions]}}
    return {"request": {"agents": sources}, "state": {"sim_id": "sim_test", "status": "completed"},
            "plan": {"questions": questions}, "agents": records}


def test_pathway_results_match_saved_reference():
    view = saved_view("pathway", ids=["017"])
    result = question_results(view, "q1")
    assert result == {
        "question": view["plan"]["questions"][0],
        "rows": [{**LEGACY_ROW, "base_agent_id": "017", "respondent_type": "pathway"}],
        "valid_count": 1, "status_counts": {"answered": 1},
        "distribution": [{"Answer": "Yes", "Count": 1, "Percent": 100.0},
                         {"Answer": "No", "Count": 0, "Percent": 0.0}],
        "profile_usage": [{"field": "income", "value": 400, "respondents": 1}],
        "pathway_usage": [{**PATH, "respondents": 1}]}
    assert table_rows(result["rows"]) == [{"agent_id": "017", "answer_status": "answered", "answer": "Yes"}]


def test_paired_agreement_counts_only_complete_closed_pairs():
    view = saved_view("paired")
    result = question_results(view, "q1")
    assert result["pair_agreement"] == {"pairs_both_answered": 2, "same_answer": 1}
    assert question_results(view, "q2")["pair_agreement"] is None
    pathway, profile = result["arms"]["pathway"], result["arms"]["profile_only"]
    assert pathway["valid_count"] == 3 and profile["valid_count"] == 2 and result["valid_count"] == 5
    assert profile["status_counts"] == {"answered": 2, "failed": 1}
    assert profile["distribution"] == [{"Answer": "Yes", "Count": 1, "Percent": 50.0},
                                       {"Answer": "No", "Count": 1, "Percent": 50.0}]
    assert profile["pathway_usage"] == [] and pathway["pathway_usage"] == [{**PATH, "respondents": 3}]
    assert profile["profile_usage"] == [{"field": "income", "value": 400, "respondents": 2}]
    assert [(r["agent_id"], r["respondent_type"]) for r in table_rows(result["rows"])] == [
        (aid, arm) for aid in ("017", "042", "099") for arm in ("Pathways", "Profile only")]


@pytest.mark.parametrize("mode", ["paired", "profile_only", "pathway"])
def test_comparison_downloads_include_all_source_agents_and_questions(tmp_path, mode):
    view = saved_view(mode)
    reader = SurveyReader(tmp_path)
    reader.metadata = lambda: view
    reader.store = SimpleNamespace(checkpoint=view["agents"].get, input=lambda **kw: view["request"])
    assert reader.export_csv() == export_csv(view)
    csv_rows = list(csv.reader(io.StringIO(reader.export_csv().decode("utf-8-sig"))))
    with io.BytesIO(reader.export_xlsx()) as stream:
        book = load_workbook(stream)
        paired = mode == "paired"
        assert book.sheetnames == ["Results", *(["Paired answers"] if paired else []), "Agent pathways", "Agent profiles"]
        rows = list(book["Results"].values)
        assert list(rows[0]) == csv_rows[0] == OLD_COLUMNS + ["base_agent_id", "respondent_type"]
        assert [["" if v is None else str(v) for v in row] for row in rows] == csv_rows
        sources = view["request"]["agents"]
        assert [r[-2:] for r in rows[1:]] == [
            (s.get("base_agent_id", s["agent_id"]), s.get("harness_variant", "pathway")) for s in sources for _ in range(2)]
        assert list(book["Agent profiles"].values) == [("agent_id", "income", "saving"),
                                                       ("017", 400, True), ("042", 400, True), ("099", 400, True)]
        paths = list(book["Agent pathways"].values)
        assert paths[0] == ("agent_id", "pathway_id", "variables", "pathway")
        assert [row[0] for row in paths[1:]] == ([] if mode == "profile_only" else ["017", "042", "099"])
        if paired:
            paired_rows = list(book["Paired answers"].values)
            assert paired_rows[0] == ("base_agent_id", "question_id", "question", "pathway_status", "pathway_answer",
                                      "profile_only_status", "profile_only_answer", "same_answer", "pathway_evidence_chain",
                                      "profile_only_evidence_chain")
            assert [row[:2] for row in paired_rows[1:]] == [
                (aid, q) for aid in ("017", "042", "099") for q in ("q1", "q2")]
            assert [row[7] for row in paired_rows[1:]] == [True, None, False, None, None, None]
            assert paired_rows[3][3:] == ("answered", '["Yes"]', "answered", '["No"]', False, '["V1", "P1"]', '["V1"]')
            assert paired_rows[5][5] == "failed"
        if mode == "profile_only":
            result = question_results(view, "q1")
            assert list(result["arms"]) == ["profile_only"] and "pair_agreement" not in result
        book.close()
