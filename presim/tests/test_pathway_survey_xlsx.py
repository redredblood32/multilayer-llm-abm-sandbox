"""Workbook source completeness, CSV parity, and saved-record compatibility."""
import copy
import csv
import io
import json
from collections import Counter
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook

from pre_simulation.pathway_builder.survey.reader import SurveyReader
from pre_simulation.pathway_builder.survey.results import CSV_COLUMNS, export_csv
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint


def result_csv_rows(book):
    return [["" if value is None else str(value) for value in row]
            for row in book["Results"].iter_rows(values_only=True)]


def snapshot(directory):
    return {p.relative_to(directory): (p.stat().st_mtime_ns, p.read_bytes())
            for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("format_name", ["legacy", "native_v1", "native_v2"])
@pytest.mark.parametrize("partial", [False, True])
def test_saved_formats_match_csv_without_writes(tmp_path, monkeypatch, format_name, partial):
    if format_name == "legacy":
        from test_pathway_survey import setup_run, Harness
        _, _, store, payload, _ = setup_run(tmp_path, monkeypatch, n=2)
        runtime = Harness(monkeypatch, store, payload)
        if partial:
            runtime.fail = ("a0", "Q2")
    else:
        from test_pathway_survey_native import Fixture
        runtime = Fixture(tmp_path, monkeypatch, count=2)
        store = runtime.store
        if format_name == "native_v1":
            request = store.input()
            request.pop("storage_format")
            atomic_write_json(store.directory / "input.json", request)
            store.update(store.state()["attempt_id"], input_fingerprint=json_fingerprint(request))
        runtime.approve()
        if partial:
            runtime.fail = ("owner0", "follow")
    runtime.run()
    assert store.state()["status"] == ("failed" if partial else "completed")
    before = snapshot(store.directory)
    reader = SurveyReader(store.directory)
    expected = export_csv(store.view())
    assert reader.export_csv() == expected
    data = reader.export_xlsx()
    with io.BytesIO(data) as stream:
        book = load_workbook(stream)
        assert result_csv_rows(book) == list(csv.reader(io.StringIO(expected.decode("utf-8-sig"))))
        assert book["Agent profiles"].max_row == 3
        assert book["Agent pathways"].max_row == (1 if format_name == "legacy" else 3)
        book.close()
    assert snapshot(store.directory) == before


@pytest.mark.parametrize("status", ["cancelled", "failed"])
def test_full_inputs_literal_values_and_one_checkpoint_read(tmp_path, status):
    agents = [
        {"agent_id": "001", "variable_names": ["income", "unused", "flag", "nested", "empty"],
         "profile": {"income": 25.5, "unused": "=SUM(1,2)", "flag": False,
                     "nested": {"東京": [0, True]}, "empty": None},
         "pathways": [
             {"kind": "edge", "source_var": "income", "target_var": "unused", "mechanism": "Used pathway"},
             {"kind": "pathway", "variables": ["unused"], "entries": [
                 {"mechanism": "=HYPERLINK(\"https://example.com\")"},
                 {"mechanism": "Never retrieved — café 🌏"}]},
         ]},
        {"agent_id": "002", "variable_names": ["flag", "other"],
         "profile": {"flag": True, "other": ["a", "b"]}, "pathways": []},
    ]
    questions = [{"question_id": qid, "question": "=Literal question", "question_type": "free_text", "options": []}
                 for qid in ["Q1", "Q2"]]
    meta = {"state": {"sim_id": "sim_test", "status": status},
            "request": {"agents": agents}, "plan": {"questions": questions}}
    record = {"status": status, "error": "Example error", "conversation": {
        "active_plan": {"current_task_index": 1}, "interaction_nodes": [{
            "survey_answer": {"question_id": "Q1", "answer_status": "answered",
                              "answer_text": "=Literal answer", "selected_option_ids": []},
            "evidence_chain": ["V1", "P1"],
            "selected_profile_facts": [{"fact_id": "V1", "domain": "income", "value": 25.5}],
        }]}}
    before = copy.deepcopy((meta, record))
    calls = Counter()

    def checkpoint(aid):
        calls[aid] += 1
        return record if aid == "001" else None

    reader = SurveyReader(tmp_path)
    reader.store = SimpleNamespace(checkpoint=checkpoint, input=lambda **_: meta["request"])
    reader.metadata = lambda: meta
    data = reader.export_xlsx()
    assert calls == {"001": 1, "002": 1}
    assert (meta, record) == before
    book = load_workbook(io.BytesIO(data))
    assert book.sheetnames == ["Results", "Agent pathways", "Agent profiles"]
    profiles = list(book["Agent profiles"].values)
    assert profiles[0] == ("agent_id", "income", "unused", "flag", "nested", "empty", "other")
    assert profiles[1] == ("001", 25.5, "=SUM(1,2)", False, '{"東京": [0, true]}', None, None)
    assert profiles[2] == ("002", None, None, True, None, None, '["a", "b"]')
    paths = list(book["Agent pathways"].values)
    assert paths[0] == ("agent_id", "pathway_id", "variables", "pathway")
    assert [row[1] for row in paths[1:]] == ["P1", "P2", "P3"]
    assert all(row[0] == "001" for row in paths[1:])
    assert paths[2][3] == '=HYPERLINK("https://example.com")'
    assert paths[3][3] == "Never retrieved — café 🌏"
    assert json.loads(paths[1][2]) == ["income", "unused"]
    results = list(book["Results"].values)
    assert results[0] == tuple(CSV_COLUMNS)
    used_paths = json.loads(results[1][CSV_COLUMNS.index("used_pathways")])
    assert [p["pid"] for p in used_paths] == [1]
    used_facts = json.loads(results[1][CSV_COLUMNS.index("used_profile_values")])
    assert [f["domain"] for f in used_facts] == ["income"]
    assert [r[4] for r in results[1:]] == ["answered", status, "not_attempted", "not_attempted"]
    for sheet in book:
        assert sheet.freeze_panes == "A2"
        assert sheet.auto_filter.ref.endswith(str(sheet.max_row))
        assert all(cell.font.bold for cell in sheet[1])
        assert all(cell.data_type != "f" for row in sheet for cell in row)
    assert book["Agent profiles"]["A2"].data_type == "s"
    assert book["Agent profiles"]["B2"].data_type == "n"
    assert book["Agent profiles"]["D2"].data_type == "b"
    assert book["Agent pathways"]["D2"].alignment.wrap_text
    assert book["Agent pathways"].column_dimensions["D"].width == 90
    book.close()
