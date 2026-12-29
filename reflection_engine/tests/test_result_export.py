from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from openpyxl import load_workbook
import pytest

from reflection_engine.Reflection_engine_main import result_export as exporter
from reflection_engine.Reflection_engine_main.result_export_workbook import Column, ExportSheet, make_sheet, write_workbook
from reflection_engine.Reflection_engine_main.result_export_grounding import normalize_profile, pathway_package_fingerprint
from simulation_engine.contracts.reflection_v2_contract import canonical_json_sha256
from simulation_engine.contracts.agent_grounding_contract import build_agent_grounding_manifest
from reflection_engine.tests.test_regression_csv_export import _export_input


def fixture():
    payload, measurement = _export_input()
    measurement["measurement_sha256"] = "fixture-measurement"
    measurement["provenance"] = {}
    measurement["identity_catalogues"] = {"action_space_catalog": {}}
    manifest_agents = []
    observations = {o["observation_id"]: o for o in measurement["observations"]}
    for n, agent in enumerate(payload["agents"]):
        profile = {"age": 42 + n, "income": 0, "unselected_variable": 1.5}
        pathways = [
            {"kind": "edge", "source_var": "age", "target_var": "income", "mechanism": "Pairwise mechanism", "explanation": "Pair explanation"},
            {"kind": "pathway", "variables": list(profile), "entries": [{"mechanism": "First mechanism", "explanation": "First explanation"}, {"mechanism": "Second mechanism"}]},
        ] if n == 0 else []
        agent["profile_fingerprint"] = canonical_json_sha256(normalize_profile(profile))
        agent["pathway_package_fingerprint"] = pathway_package_fingerprint(pathways)
        manifest_agents.append({"source_profile_id": n, "element_id": agent["agent_id"], "agent_type": agent["agent_type"], "profile": profile, "pathways": pathways})
        for decision in agent["decisions"]:
            decision["memory_view"] = []
            for task in decision["tasks"]:
                task.update(title="Task title", instruction="=Keep this literal task instruction", kind="question")
                if task["status"] != "completed":
                    continue
                obs = observations[f"{decision['decision_context_id']}::{task['task_id']}"]
                action = obs["realised_action"]
                task.update(answer={"key": action["key"], "label": action["label"], "raw": "=Do not execute this answer"}, outcome_contract={"mode": "catalogue", "options": [{"key": action["key"], "label": action["label"]}]}, profile_facts=[{"domain": "age", "value": profile["age"], "role": "direct_candidate"}], pathways=[])
                measurement["identity_catalogues"]["action_space_catalog"][action["action_space_id"]] = task["outcome_contract"]
    payload["simulation_context"] = {"docking_protocol_table": []}
    manifest = build_agent_grounding_manifest(run_id=payload["run_id"], producer_stage="memory_pathway", agents=manifest_agents)
    cohort_results = {}
    for obs in measurement["observations"]:
        if obs["observation_id"].endswith("T2"):
            continue  # This fixture deliberately has a semantic failure on T2.
        type_id = obs["agent_type_id"]
        action = obs["realised_action"]
        cohort_id = f"cohort-{type_id}"
        cohort_results[type_id] = {"cohort_catalog": {cohort_id: {"observation_ids": [obs["observation_id"]], "observation_count": 1, "distinct_agent_count": 1, "context_values": {}, "category_states": {}}}, "action_distributions": [{"cohort_id": cohort_id, "action_space_id": action["action_space_id"], "action_key": action["key"], "action_label": action["label"], "count": 1, "share": 1.0}]}
    result = {"run_id": payload["run_id"], "measurement_sha256": measurement["measurement_sha256"], "cohort_results": cohort_results}
    return SimpleNamespace(run_id="reflection-one", uploaded_json=payload, measurement=measurement, result=result), manifest


def sheet(tables, filename, name):
    return next(s for s in tables.workbooks[filename] if s.name == name)


def docking(number, sender, receiver, *, context="context-household", dp=1, tick=2, status="landed", step="agent_step"):
    return {"docking_id": f"docking-{number}", "decision_context_id": context, "decision_point": dp, "tick": tick, "delivery_status": status, "step_id": step, "payload": {"sender_id": sender, "receiver_id": receiver, "element_type": "agent", "content": [], "narrative": ""}}


def test_source_and_measured_outcomes_must_agree(tmp_path):
    record, manifest = fixture()
    record.uploaded_json["agents"][0]["decisions"][0]["tasks"][0]["answer"]["key"] = "different"
    with pytest.raises(ValueError, match="answer disagree"):
        exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)


def test_existing_statistical_results_keep_values_and_readable_references(monkeypatch):
    from reflection_engine.tests.test_reflection_regression import _measurement, _request
    from reflection_engine.Reflection_engine_main import reflection_regression as regression
    from reflection_engine.Reflection_engine_main.result_export_charts import _statistical_sheets
    measurement = _measurement()
    result = regression.run_reflection_regression(measurement, _request(measurement))
    source = SimpleNamespace(observation_sources={}, shared={})
    for obs in measurement["observations"]:
        key = obs["observation_id"]
        source.observation_sources[key] = key
        source.shared[key] = {"simulation_run_id": measurement["run_id"], "agent_id": obs["agent_id"], "agent_type": obs["agent_type"], "decision_point": obs["context"]["decision_point"], "tick": obs["context"]["tick"], "task_number": 1}
    def forbidden(*args, **kwargs):
        raise AssertionError("Export must never fit a model")
    monkeypatch.setattr(regression, "run_reflection_regression", forbidden)
    monkeypatch.setattr(regression, "fit_categorical_logit", forbidden)
    issues = []
    tables = _statistical_sheets({"one": result, "duplicate": result}, measurement, source, {"AT_CITIZEN": "Citizen"}, lambda space: {"mode": "catalogue"}, issues)
    assert not issues
    by_name = {s.name: s for s in tables}
    assert len(by_name["Model specifications"].rows) == 2
    assert len(by_name["Model samples"].rows) == 480
    assert [r["coefficient"] for r in by_name["Coefficients"].rows] == [r["coefficient"] for r in result["tables"]["coefficient_table"]]
    assert all(r["analysis_number"] == "Analysis 1" for s in tables for r in s.rows)
    variable = next(r for r in by_name["Model variables"].rows if r["source_kind"] == "theme_presence")
    assert variable["display_label"] in variable["variable"]
    assert variable["source_field"] == variable["variable"]
    encoded = json.dumps([s.rows for s in tables])
    assert "HLC_RISK" not in encoded
    assert "RT_PROTECTIVE_ACTION" not in encoded
    assert result["analysis_id"] not in encoded
    assert not any("sha256" in c.name for s in tables for c in s.columns)
    assert all("task_number" in r and "observation_id" not in r for r in by_name["Model samples"].rows)
    wrong = deepcopy(measurement)
    wrong["measurement_sha256"] = "another measurement"
    assert not _statistical_sheets({"wrong": result}, wrong, source, {"AT_CITIZEN": "Citizen"}, lambda space: {}, issues)
    assert "different measurement" in issues[-1].explanation


def test_values_joins_missing_measurements_and_full_pathways(tmp_path):
    record, manifest = fixture()
    before = deepcopy((record.uploaded_json, record.measurement, manifest))
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    decisions = sheet(tables, "tasks.xlsx", "Decisions")
    assert len(decisions.rows) == 2
    row = decisions.rows[0]
    assert row["agent_id"] == "001234567890123456789"
    assert row["task_1_content"].startswith("=")
    assert row["task_1_answer_text"].startswith("=")
    assert row["task_1_profile__age"] == 42
    assert row["task_3_status"] == "failed"
    assert row["task_3_answer_text"] == "ERROR"
    assert row["docking_total"] == 0
    assert row["used_docking_protocol"] == "No"
    assert decisions.rows[1].get("task_2_title") is None
    labels = sheet(tables, "labels.xlsx", "Labels")
    assert len(labels.rows) == 3
    failed_measurement = next(row for row in labels.rows if row["task_number"] == 2)
    household_themes = [c.name for c in labels.columns if c.name.startswith("theme__household")]
    assert all(failed_measurement[c] == "ERROR" for c in household_themes)
    assert failed_measurement["has_been_contacted"] == 0
    assert all(row["task_number"] <= 2 for row in labels.rows)
    profiles = sheet(tables, "profiles_pathways.xlsx", "Profiles").rows
    assert profiles[0]["profile__unselected_variable"] == 1.5
    assert profiles[0]["profile__income"] == 0
    assert profiles[0]["pathway_count"] == 2
    assert profiles[0]["pathway_mechanism_count"] == 3
    assert profiles[1]["pathway_count"] == 0
    paths = sheet(tables, "profiles_pathways.xlsx", "Pathways").rows
    assert len(paths) == 3
    assert [(r["pathway_number"], r["mechanism_number"]) for r in paths] == [(1, 1), (2, 1), (2, 2)]
    assert paths[1]["explanation"] == "First explanation"
    assert (record.uploaded_json, record.measurement, manifest) == before


def test_docking_and_contact_are_scoped_deduplicated_and_separate(tmp_path):
    record, manifest = fixture()
    agent, other = record.uploaded_json["agents"]
    aid, oid = agent["agent_id"], other["agent_id"]
    rows = [docking(1, aid, oid), docking(2, aid, oid, status="rejected"), docking(3, aid, oid, context="previous", dp=0), docking(4, "broadcast-source", aid, context=None, dp=0, step="generator_cycle_0")]
    record.uploaded_json["simulation_context"]["docking_protocol_table"] = rows + [deepcopy(rows[0])]
    message = {"source_agent_id": oid, "direction": "inbound", "status": "landed", "decision_point": 1, "tick": 2, "memory_event_id": "m1"}
    agent["decisions"][0]["memory_view"] = [message, {**message, "memory_expansion_ordinal": 2}, {**message, "source_agent_id": "broadcast-source", "memory_event_id": "m2"}, {**message, "memory_event_id": "future", "tick": 3}, {**message, "memory_event_id": "rejected", "status": "rejected"}, {**message, "source_agent_id": aid, "memory_event_id": "self"}]
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    row = sheet(tables, "tasks.xlsx", "Decisions").rows[0]
    assert (row["docking_total"], row["docking_landed"], row["docking_rejected"]) == (2, 1, 1)
    assert row["used_docking_protocol"] == "Yes"
    assert row["has_been_contacted"] == "Yes"
    assert row["received_broadcast_before_decision"] == "Yes"
    assert row["incoming_agent_messages_before_decision"] == row["incoming_broadcast_messages_before_decision"] == 1


def test_missing_and_mismatched_grounding_never_promotes_selected_evidence(tmp_path):
    record, manifest = fixture()
    manifest["agents"][0]["profile"]["age"] = 99  # Rebuild a valid manifest with the wrong content.
    manifest.pop("manifest_fingerprint")
    manifest.pop("population_fingerprint")
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    profile = sheet(tables, "profiles_pathways.xlsx", "Profiles").rows[0]
    assert profile["profile__age"] == "ERROR"
    assert profile["profile_inventory_status"] == "ERROR"
    assert profile["pathway_count"] == "ERROR"
    assert sheet(tables, "tasks.xlsx", "Decisions").rows[0]["task_1_profile__age"] == 42
    missing = exporter.build_export_tables(record=record, grounding_source=tmp_path / "missing.json", repo_root=tmp_path)
    assert all(r["profile__age"] == "ERROR" for r in sheet(missing, "profiles_pathways.xlsx", "Profiles").rows)


@pytest.mark.parametrize("mutation", ["duplicate_decision", "duplicate_task", "wrong_agent", "wrong_run", "missing_observation"])
def test_ambiguous_or_mismatched_joins_stop(mutation, tmp_path):
    record, manifest = fixture()
    if mutation == "duplicate_decision":
        record.uploaded_json["agents"][0]["decisions"] *= 2
    elif mutation == "duplicate_task":
        record.uploaded_json["agents"][0]["decisions"][0]["tasks"] *= 2
    elif mutation == "wrong_agent":
        record.measurement["observations"][0]["agent_id"] = "OFF-2"
    elif mutation == "wrong_run":
        record.measurement["run_id"] = "different"
    else:
        record.measurement["observations"].pop()
    with pytest.raises(ValueError):
        exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)


def test_repeated_decision_point_at_another_tick_stays_separate(tmp_path):
    record, manifest = fixture()
    decision = deepcopy(record.uploaded_json["agents"][0]["decisions"][0])
    decision.update(tick=3, decision_context_id="next-tick", tasks=[])
    record.uploaded_json["agents"][0]["decisions"].append(decision)
    rows = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path).workbooks["tasks.xlsx"][0].rows
    assert [(r["decision_point"], r["tick"]) for r in rows[:2]] == [(1, 2), (1, 3)]


def test_chart_counts_and_phi_reconstruct_from_support(tmp_path):
    record, manifest = fixture()
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    assert len(sheet(tables, "chart_data.xlsx", "Cohort members").rows) == 2
    for row in sheet(tables, "chart_data.xlsx", "Action distributions").rows:
        assert row["count"] == row["denominator"] == 1
        assert row["proportion"] == 1
    for row in sheet(tables, "chart_data.xlsx", "Theme cooccurrence").rows:
        assert sum(row[k] for k in ("both", "left_only", "right_only", "neither")) == row["denominator"]
        assert row["phi"] is None  # Single-observation populations are constant.


def test_four_workbooks_literal_values_guides_and_numbered_exports(tmp_path):
    record, manifest = fixture()
    exported = exporter.export_reflection_results(record=record, destination=tmp_path, grounding_source=manifest, repo_root=tmp_path)
    assert len(exported.files) == 4
    for path in exported.files:
        wb = load_workbook(path, data_only=False)
        assert wb.sheetnames[-1] == "Guide"
        guide = list(wb["Guide"].values)
        assert guide[0] == ("sheet", "column", "definition", "type_and_units", "coding_and_missing_values")
        definitions = [(r[0], r[1]) for r in guide[1:] if r[1] != "[row and joins]"]
        assert len(definitions) == len(set(definitions))
        for ws in wb.worksheets[:-1]:
            for cell in ws[1]:
                assert (ws.title, cell.value) in definitions
            assert ws.freeze_panes == "A2"
        if path.name == "tasks.xlsx":
            ws = wb["Decisions"]
            cols = {c.value: c.column for c in ws[1]}
            assert ws.cell(2, cols["agent_id"]).value == "001234567890123456789"
            assert ws.cell(2, cols["task_1_content"]).data_type == "s"
            assert ws.cell(2, cols["task_1_content"]).value.startswith("=")
        wb.close()
    again = exporter.export_reflection_results(record=record, destination=tmp_path, grounding_source=manifest, repo_root=tmp_path)
    assert again.directory.name == exported.directory.name + "_2"
    assert exported.directory.is_dir()


def test_write_failure_never_publishes_partial_export(tmp_path, monkeypatch):
    record, manifest = fixture()
    real_writer = exporter.write_workbook
    def failing_writer(path, sheets):
        if path.name == "labels.xlsx":
            raise OSError("disk full")
        real_writer(path, sheets)
    monkeypatch.setattr(exporter, "write_workbook", failing_writer)
    with pytest.raises(OSError, match="disk full"):
        exporter.export_reflection_results(record=record, destination=tmp_path, grounding_source=manifest, repo_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_writer_continuations_preserve_values_and_last_guide(tmp_path):
    text = "Long text " * 7000
    rows = [{**{f"v{n}": f"row{r}-col{n}" for n in range(9)}, "text": text if r == 0 else "short"} for r in range(7)]
    export_sheet = make_sheet("Data", rows, "One record per source row.")
    path = tmp_path / "split.xlsx"
    write_workbook(path, [export_sheet], max_rows=5, max_columns=6)
    wb = load_workbook(path)
    assert wb.sheetnames[-1] == "Guide"
    assert len([n for n in wb.sheetnames if n.startswith("Data")]) == 4
    long_sheet = wb["Long text"]
    pieces = list(long_sheet.values)[1:]
    primary_sheet, row_number, column, _, _ = pieces[0]
    primary = wb[primary_sheet]
    index = [c.value for c in primary[1]].index(column) + 1
    reconstructed = primary.cell(row_number, index).value + "".join(r[4] for r in pieces)
    assert reconstructed == text
    # Horizontal parts preserve the same source_row reference.
    assert wb["Data_c1_r1"].cell(2, 1).value == wb["Data_c2_r1"].cell(2, 1).value == 1
    wb.close()


def test_unknown_non_agent_sender_is_not_silently_a_generator(tmp_path):
    record, manifest = fixture()
    record.uploaded_json["agents"][0]["decisions"][0]["memory_view"] = [{"source_agent_id": "unknown", "direction": "inbound", "status": "landed", "decision_point": 0, "tick": 1, "memory_event_id": "m1"}]
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    assert tables.workbooks["tasks.xlsx"][0].rows[0]["received_broadcast_before_decision"] == "ERROR"


def test_missing_docking_table_is_error_not_zero(tmp_path):
    record, manifest = fixture()
    record.uploaded_json["simulation_context"].pop("docking_protocol_table")
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    assert tables.workbooks["tasks.xlsx"][0].rows[0]["docking_total"] == "ERROR"


def test_task_ordinals_have_no_three_task_limit(tmp_path):
    record, manifest = fixture()
    record.uploaded_json["agents"][0]["decisions"][0]["tasks"][0]["task_ordinal"] = 9
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    decisions = sheet(tables, "tasks.xlsx", "Decisions")
    assert decisions.rows[0]["task_9_answer_text"].startswith("=")
    assert any(row["task_number"] == 9 for row in sheet(tables, "labels.xlsx", "Labels").rows)


def test_automatic_resolution_reads_canonical_staged_manifests(tmp_path):
    record, manifest = fixture()
    path = tmp_path / "sim/runtime_data/presim-source-run/memory_pathway_output/canonical/agent_grounding_memory_pathway_presim-source-run.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    tables = exporter.build_export_tables(record=record, repo_root=tmp_path)
    assert sheet(tables, "profiles_pathways.xlsx", "Profiles").rows[0]["profile__unselected_variable"] == 1.5


def test_recorded_missing_state_is_error_but_inapplicable_state_is_blank(tmp_path):
    record, manifest = fixture()
    record.uploaded_json["agents"][1]["decisions"][0]["surroundings"].append({"source": "NETWORK", "path": '$["messages"]', "value": None})
    tables = exporter.build_export_tables(record=record, grounding_source=manifest, repo_root=tmp_path)
    rows = sheet(tables, "labels.xlsx", "Labels").rows
    officer = next(row for row in rows if row["agent_type"] == "Officer")
    assert officer["state__network__messages"] == "ERROR"
    assert any(row["state__network__messages"] == 3 for row in rows)
    assert any("source records this state field" in issue.explanation for issue in tables.issues)


def test_unwritable_destination_and_interruption_publish_nothing(tmp_path, monkeypatch):
    record, manifest = fixture()
    with pytest.raises(FileNotFoundError):
        exporter.export_reflection_results(record=record, destination=tmp_path / "missing", grounding_source=manifest)
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            exporter.export_reflection_results(record=record, destination=tmp_path, grounding_source=manifest)
    finally:
        tmp_path.chmod(0o700)
    def interrupted(path, sheets):
        path.write_bytes(b"unfinished workbook")
        raise KeyboardInterrupt()
    monkeypatch.setattr(exporter, "write_workbook", interrupted)
    with pytest.raises(KeyboardInterrupt):
        exporter.export_reflection_results(record=record, destination=tmp_path, grounding_source=manifest)
    assert not list(tmp_path.iterdir())
