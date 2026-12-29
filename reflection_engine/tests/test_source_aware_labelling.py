"""Source-aware contracts, using local model doubles and isolated measurements."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from reflection_engine.Reflection_engine_main import reflection_measurement as core
from reflection_engine.Reflection_engine_main.dataset_measurement import (
    run_dataset_measurement, open_measurement, export_dataset,
)
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_main.labelling_codebook import LabellingCodebook
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import HierarchicalMapReduceConsolidator
from reflection_engine.Reflection_engine_main.reflection_execution_store import reflection_execution_policy_sha256
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import default_reflection_llm_configuration
from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import build_fixture
from reflection_engine.tests.test_hierarchical_consolidator import _signal, _singleton_oracle
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings

BOOK = Path(__file__).resolve().parents[1] / "tests/fixtures/labelling_codebook.json"


def test_twenty_agents_two_exact_rules_and_fixed_lineage(tmp_path):
    document = json.loads(BOOK.read_text())
    signals = [dict(_signal(i, f"warning confidence {i}"), category_key="warning_trust") for i in range(20)]
    signals += [_signal(21, "waitingForConfirmation"), _signal(22, "WAITING for confirmation"),
                _signal(23, "Waiting_for_confirmation"), _signal(24, "Trust in Official Warnings"),
                dict(_signal(25, "Trust in Official Warnings"), category_key="confirmation_cues"),
                dict(_signal(26, "local status cited"), category_key="system_local_status")]
    def run(rows, type_id, callback, embeddings=distinct_label_embeddings):
        return HierarchicalMapReduceConsolidator(checkpoint_dir=tmp_path, llm_options={
            "labelling_codebook": document, "hierarchical_llm": callback,
            "semantic_embedding_callable": embeddings,
        }).consolidate(run_id="test", agent_type=type_id, agent_type_id=type_id, normalized_agent_type=type_id,
                       signals=[dict(row, agent_type_id=type_id) for row in rows])
    def rename(wire):
        result = _singleton_oracle(wire)
        for output, item in zip(result["groups"]["rows"], wire["items"]["rows"]):
            if item[-2]:
                output[:2] = ["Changed by fixture", "Wrong definition"]
        return result
    result = run(signals, "type-a", rename)
    assert result["ok"]
    inventory = result["inventory"]
    assert len(inventory) == 5
    trust = next(r for r in inventory if r.get("category_key") == "warning_trust")
    assert (trust["support_count"], trust["agent_count"], trust["observation_count"]) == (20, 20, 20)
    assert trust["direction_counts"] == {"positive": 10, "negative": 10}
    assert next(r for r in inventory if r["strict_comparison_key"] == "waiting for confirmation")["support_count"] == 3
    assert len(result["inventory_membership"]) == len(signals)
    cats = {r["category_key"]: r for r in result["categories"]}
    assert cats["warning_trust"]["label"] == "Trust in Official Warnings"
    assert any(
        capsule.get("overridden_model_text", {}).get("label") == "Changed by fixture"
        for record in result["checkpoints"] for capsule in (record.get("output") or {}).get("capsules", [])
    )
    assert cats["system_local_status"]["supporting_inventory_ids"] == [
        next(r["inventory_id"] for r in inventory if r.get("system_only"))]
    assert cats["warning_trust"]["category_id"] == next(
        r["category_id"] for r in run(signals[:2], "type-b", rename)["categories"] if r["category_key"] == "warning_trust")
    def unexpected(_wire):
        pytest.fail("Validated broad checkpoints must be reused")
    assert run(list(reversed(signals)), "type-a", unexpected)["dictionary"] == result["dictionary"]

    # Give distinct fixed categories identical embeddings and propose an invalid broad merge.
    attempts = 0
    def merge_then_repair(wire):
        nonlocal attempts
        attempts += 1
        response = _singleton_oracle(wire)
        if attempts == 1:
            refs = [r[0] for r in wire["items"]["rows"]]
            response["groups"]["rows"] = [["Combined", "", refs]]
        return response
    protected = run([signals[0], *signals[-2:]], "type-c", merge_then_repair,
                    lambda labels: [[1.0] + [0.0] * 4095 for _ in labels])
    assert protected["ok"] and len(protected["categories"]) == 3
    assert any(issue["code"] == "fixed_conflict" for record in protected["checkpoints"]
               for issue in record.get("validation_issues", []))


@pytest.mark.parametrize("pathway_first", [True, False])
@pytest.mark.parametrize("fallback", [False, True])
def test_routing_through_profiles_cohorts_view_and_export(tmp_path, pathway_first, fallback):
    document = json.loads(BOOK.read_text())
    document["profile_domains"].append({
        "domain": "mobility", "level_rule": "explicit", "level_map": {"independent": "positive"},
        "category_key": "transport", "codebook_key": "profile.mobility", "neutral_label": "mobility",
    })
    payload = build_fixture("smoke")
    task = payload["agents"][0]["decisions"][0]["tasks"][0]
    if fallback:
        task["profile_facts"][0]["value"] = "usually independent"
    steps = task["responder"]["reasoning_steps"]
    if pathway_first:
        steps[1], steps[2] = steps[2], steps[1]
    else:
        # A second evidence record can cite the same range of the same profile.
        task["profile_facts"].append(dict(task["profile_facts"][0], fact_id="V6"))
        steps.insert(3, dict(steps[1], evidence_id="V6"))
    task["responder"]["evidence_chain"] = [s["evidence_id"] for s in steps]
    # Give this pathway an explicit mobility mention to link to the cited V.
    task["pathways"][0]["mechanism"] = "Independent mobility makes leaving feasible."
    def label(request):
        assert "codebook_catalogue" in request
        out = []
        for item in request["items"]:
            c = item["context"]
            assert c["source_family"] != "surroundings"
            assert c["segment_text"] != "mobility: independent"
            atoms = []
            if c["segment_text"] == task["pathways"][0]["mechanism"]:
                atoms.append(dict(crop_text="Independent mobility", occurrence=1, local_label="mobility",
                                  semantic_label="negative", signal_kind="variable_mention", codebook_key="profile.mobility",
                                  atomic_note="Pathway mentions mobility.", confidence="high"))
            if c["source_family"] == "profile" and c["segment_text"] == "mobility: usually independent":
                atoms.append(dict(crop_text="usually independent", occurrence=1, local_label="mobility",
                                  semantic_label="positive", signal_kind="variable_mention", codebook_key="profile.mobility",
                                  atomic_note="The cited profile describes mobility.", confidence="high"))
            out.append({"item_id": item["item_id"], "atoms": atoms})
        return {"results": out}
    opts = {"labelling_codebook": document, "atomic_batch_labeler": label,
            "semantic_embedding_callable": distinct_label_embeddings, "hierarchical_llm": _singleton_oracle}
    expected = core.run_reflection_measurement(payload, llm_options=opts)
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(payload))
    ref = import_local_file(path, tmp_path / "imports")
    result = run_dataset_measurement(ref, output_dir=tmp_path / "measured", llm_options=opts)
    with open_measurement(result) as reader:
        measured = reader.materialize()
    def counts(m):
        return sorted((r["agent_type_id"], r["highlevel_id"], r["category_present"], r["observation_id"])
                      for r in m["tables"]["category_presence_table"])
    assert counts(expected) == counts(measured)
    assert measured["codebook_sha256"] == LabellingCodebook(document).sha256
    provenance = measured["provenance"]["chain_step_table"]
    assert any(r.get("fallback_reason") == "unmapped_profile_domain" for r in provenance)
    assert any(r.get("fallback_reason") == "unmapped_surroundings" and r["labelling_route"] == "evidence_only"
               for r in provenance)
    expected_families = ["pathway", "profile"] if pathway_first else ["profile", "pathway", "profile"]
    signal = next(r for r in measured["tables"]["low_level_signal_table"]
                  if len(r["source_span_ids"]) == len(expected_families))
    assert len(set(signal["source_span_ids"])) == len(expected_families)
    assert (signal["label_origin"], signal["direction"], signal["codebook_key"]) == (
        "llm" if fallback else "deterministic", "positive", "profile.mobility")
    if fallback:
        assert signal["fallback_reason"] == "unmapped_profile_value"
    assert sum(r["observation_id"] == signal["observation_id"] and r.get("codebook_key") == "profile.mobility"
               for r in measured["tables"]["low_level_signal_table"]) == 1
    observation = next(r for r in measured["observations"] if r["observation_id"] == signal["observation_id"])
    spans = {r["source_span_id"]: r for r in measured["tables"]["source_span_table"]}
    assert [spans[key]["source_family"] for key in signal["source_span_ids"]] == expected_families
    assert core.build_controlled_cohorts(measured, agent_type=signal["agent_type"], configuration={
        "agent_type": signal["agent_type"], "run_id": measured["run_id"], "context_controls": dict(core.DEFAULT_CONTEXT_CONTROLS),
        "controlled_highlevel_ids": [],
    })["counts"]
    assert export_dataset(result, tmp_path)["row_counts"]["source_span_table"] >= 2
    changed = deepcopy(document)
    changed["categories"][0]["definition"] += " (revised)"
    with pytest.raises(ValueError, match="differs"):
        run_dataset_measurement(ref, output_dir=tmp_path / "measured", llm_options={**opts, "labelling_codebook": changed})
    config = default_reflection_llm_configuration()
    assert len({reflection_execution_policy_sha256(c) for c in
                [config, {**config, "labelling_codebook": document}, {**config, "labelling_codebook": changed}]}) == 3


def test_frozen_configuration_and_fallback_validation(tmp_path):
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionStore
    from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import _validated_step_atoms

    payload = build_fixture("smoke")
    path = tmp_path / "codebook.json"
    path.write_bytes(BOOK.read_bytes())
    options = core._llm_options(None, {"labelling_codebook_path": str(path)})
    book = options["_labelling_codebook"]
    store = ReflectionExecutionStore(tmp_path / "runs")
    configuration = {**default_reflection_llm_configuration(), "labelling_codebook": book.document}
    store.start(run_id="source-aware", uploaded_file_name="fixture.json", uploaded_file_hash="fixture",
                 source_uploaded_json=payload, execution_json=payload, llm_configuration=configuration,
                 progress_context={}, progress_snapshot={})
    path.rename(tmp_path / "moved.json")
    frozen = store.load_frozen_input("source-aware")["frozen"]
    assert frozen["codebook_sha256"] == book.sha256
    assert frozen["llm_configuration"]["labelling_codebook"] == book.document
    unit = core._prepare_measurement_inputs(payload).context.answer_units[0]
    step = next(s for s in unit.chain_steps if s.evidence.normalized_family == "profile")
    atom = dict(crop_text=step.rendered_segment_text, occurrence=1, local_label="mobility",
                semantic_label="mixed", signal_kind="variable_mention", codebook_key=None,
                atomic_note="Profile mentions mobility.", confidence="high")
    validated = _validated_step_atoms({"atoms": [atom]}, step, book)
    assert validated[0]["label_origin"] == "llm"
    assert validated[0]["fallback_reason"] == "unmapped_profile_domain"
    with pytest.raises(ValueError, match="catalogue key"):
        _validated_step_atoms({"atoms": [dict(atom, codebook_key="surr.abm.subgrid_colour")]}, step, book)


def test_profile_value_routes_respect_units_and_nominal_maps():
    book = LabellingCodebook(json.loads(BOOK.read_bytes()))
    def route(domain, value):
        step = SimpleNamespace(rendered_segment_text=f"{domain}: {value}", evidence=SimpleNamespace(
            normalized_family="profile", typed={"profile_domain": domain, "profile_value": value}))
        return book.route(step)
    days = "days of emergency food and water at home"
    for value in ("2 weeks", "1 to 7 days", "7 days remaining"):
        assert route(days, value) == (None, "unmapped_profile_value")
    for value, level in ((2, "negative"), ("3 days", "negative"), (3.5, "mixed"), ("7 days", "positive")):
        atoms, reason = route(days, value)
        assert reason is None and atoms[0]["semantic_label"] == level
    for value in (None, "", "unlisted country"):
        assert route("country of birth", value) == (None, "unmapped_profile_value")
    assert route("country of birth", "Australia")[0][0]["semantic_label"] == "mixed"


def test_catalogue_keys_match_model_signal_kind():
    from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import validate_atomic_batch_response

    book = LabellingCodebook(json.loads(BOOK.read_bytes()))
    unit = core._prepare_measurement_inputs(build_fixture("smoke")).context.answer_units[0]
    step = next(s for s in unit.chain_steps if s.evidence.normalized_family == "pathway")
    profile_key = next(v["codebook_key"] for v in book.domains.values() if v["category_key"] == "warning_trust")
    scenario_key = "scenario.official_warning"
    atom = dict(crop_text=step.rendered_segment_text, occurrence=1, local_label="warning",
                semantic_label="mixed", atomic_note="Mentions a warning.", confidence="high")
    for key, kind, accepted in (
        (profile_key, "intention", False), (profile_key, "scenario_observation", False),
        (scenario_key, "variable_mention", False), (scenario_key, "appraisal", False),
        (profile_key, "variable_mention", True), (scenario_key, "scenario_observation", True),
        (None, "intention", True), (None, "variable_mention", True), (None, "scenario_observation", True),
    ):
        entry = dict(item_id=step.chain_step_id, atoms=[dict(atom, codebook_key=key, signal_kind=kind)])
        valid, errors, anomalies = validate_atomic_batch_response({"results": [entry]}, [(unit, step)], book=book)
        assert not anomalies
        if accepted:
            assert not errors and valid[step.chain_step_id][0]["codebook_key"] == key
        else:
            assert not valid and "requires signal_kind" in errors[step.chain_step_id]


@pytest.mark.parametrize("change", ["prompt", "routing", "validation"])
def test_resume_detects_source_aware_implementation_changes(tmp_path, monkeypatch, change):
    from reflection_engine.Reflection_engine_main.llm_agents import agent_atomic_labeler as labeler
    from reflection_engine.Reflection_engine_main.reflection_execution_store import (
        ReflectionExecutionStore, ReflectionExecutionIncompatible,
    )

    book = json.loads(BOOK.read_bytes())
    legacy = default_reflection_llm_configuration()
    legacy_policy = reflection_execution_policy_sha256(legacy)
    config = {**legacy, "labelling_codebook": book}
    run_store = ReflectionExecutionStore(tmp_path / "runs")
    payload = build_fixture("smoke")
    run_store.start(run_id="fixture", uploaded_file_name="source.json", uploaded_file_hash="fixture",
                    source_uploaded_json=payload, execution_json=payload, llm_configuration=config,
                    progress_context={}, progress_snapshot={})
    frozen = run_store.load_frozen_input("fixture")["frozen"]
    if change == "prompt":
        monkeypatch.setattr(labeler, "_source_aware_prompt", lambda request, *, batch: "revised prompt")
    elif change == "routing":
        monkeypatch.setattr(LabellingCodebook, "route", lambda self, step: ([], None))
    else:
        monkeypatch.setattr(labeler, "_validated_step_atoms", lambda payload, step, book: [])
    assert reflection_execution_policy_sha256(legacy) == legacy_policy
    with pytest.raises(ReflectionExecutionIncompatible, match="processing rules"):
        run_store.load_frozen_input("fixture")
    assert run_store.load_frozen_input_for_reporting("fixture")["frozen"] == frozen


def test_dataset_resume_rejects_stale_policy_and_progress_binding(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_main.grouping_checkpoints import read_grouping_checkpoints
    from reflection_engine.Reflection_engine_main.llm_agents import agent_atomic_labeler as labeler
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionStore

    source = tmp_path / "source.json"
    source.write_text(json.dumps(build_fixture("smoke")))
    ref = import_local_file(source, tmp_path / "imports").to_dict()
    configuration = {**default_reflection_llm_configuration(), "labelling_codebook": json.loads(BOOK.read_bytes())}
    store = ReflectionExecutionStore(tmp_path / "runs")
    record = store.start(run_id="dataset", uploaded_file_name=source.name, uploaded_file_hash=ref["raw_sha256"],
                         source_uploaded_json=ref, execution_json=ref, llm_configuration=configuration,
                         progress_context={}, progress_snapshot={})
    def empty_labels(request):
        return {"results": [{"item_id": item["item_id"], "atoms": []} for item in request["items"]]}
    options = {"atomic_batch_labeler": empty_labels, "hierarchical_llm": _singleton_oracle,
               "semantic_embedding_callable": distinct_label_embeddings}
    directory = record.run_dir / "dataset_measurement"
    result = run_dataset_measurement(ref, output_dir=directory, llm_configuration=configuration, llm_options=options)
    assert read_grouping_checkpoints(record, {}) == (len(result["agent_types"]), None)
    monkeypatch.setattr(labeler, "_source_aware_prompt", lambda request, *, batch: "revised prompt")
    with pytest.raises(ValueError, match="labelling policy differs"):
        run_dataset_measurement(ref, output_dir=directory, llm_configuration=configuration, llm_options=options)
    with sqlite3.connect(result["dataset_path"]) as db:
        binding = json.loads(db.execute("SELECT payload FROM metadata WHERE name='binding'").fetchone()[0])
        for key in ("source", "model", "codebook_sha256", "labelling_method", "atomic_policy_sha256"):
            with db:
                db.execute("UPDATE metadata SET payload=? WHERE name='binding'",
                           (json.dumps({**binding, key: "other"}),))
            assert read_grouping_checkpoints(record, {}) is None
