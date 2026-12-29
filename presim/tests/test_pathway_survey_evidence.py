"""Complete question evidence, pinned prompts and pre-fix recovery parity."""
import copy
import json

import pytest

from test_pathway_survey_native import Fixture, QUESTIONS
from test_pathway_survey_batches import rewrite_request, retry
from pre_simulation.pathway_builder.survey.harness import evidence, policy, preparation, prompts, legacy_prompts
from pre_simulation.pathway_builder.retrieval.chat_rag import enumerate_pathways
from pre_simulation.pathway_builder.survey.resume import read_preparation_manifest, manifest_path
from pre_simulation.pathway_builder.survey.read_model import interactions
from pre_simulation.pathway_builder.survey.results import survey_rows, export_csv, question_results
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint, atomic_write_json


def source_fixture():
    source = {"agent_id": "A", "variable_names": ["budget", "mobility", "unknown", "absent", "element_id", "_meta"],
              "profile": {"budget": "limited", "mobility": "able", "unknown": None,
                          "element_id": "metadata", "_meta": "metadata"},
              "pathways": [
                  {"kind": "edge", "source_var": "budget", "target_var": "mobility",
                   "mechanism": "Affordable feasible travel", "explanation": "Budget is limited; mobility permits walking."},
                  {"kind": "pathway", "variables": ["budget", "unknown", "absent", "element_id", "_meta", "unsupplied"],
                   "entries": [None, {"mechanism": ""}, {"mechanism": "First", "explanation": "First explanation."},
                               {"mechanism": "FIRST", "explanation": "Duplicate must not replace first."},
                               {"mechanism": "Second", "explanation": "Assumes an ample budget and claims an unknown value."}]},
                  {"kind": "pathway", "variables": ["mobility"], "reasonings": ["Older mechanism"]}]}
    source["fingerprint"] = json_fingerprint(source)
    return source


def package(source=None, *, enriched=True):
    source = source or source_fixture()
    owner = {"project_id": "p", "sim_id": "s", "agent_id": source["agent_id"], "source_fingerprint": source["fingerprint"]}
    paths = enumerate_pathways(source["pathways"])
    value = evidence.project(owner, source, [{"domain": "mobility", "role": "direct_candidate"}], paths,
                             {"hits": [{"pid": 1, "score": .7}], "retrieved_count": 4}, enriched=enriched)
    return value, source, owner


def test_full_source_projection_keeps_ids_roles_and_unknown_values():
    value, source, owner = package()
    assert [(p["id"], p["explanation"]) for p in value["pathways"]] == [
        ("P1", "Budget is limited; mobility permits walking."), ("P2", "First explanation."),
        ("P3", "Assumes an ample budget and claims an unknown value."), ("P4", "")]
    assert [(f["id"], f["field"], f["role"], f["value"]) for f in value["profile_facts"]] == [
        ("V2", "mobility", "direct_candidate", "able"), ("V1", "budget", "context", "limited"),
        ("V3", "unknown", "context", None), ("V4", "absent", "context", None)]
    assert value["pathways"][0]["profile_fact_ids"] == ["V1", "V2"]
    assert value["pathways"][1]["profile_fact_ids"] == ["V1", "V3", "V4"]
    assert value["catalogue"]["P3"]["source"]["explanation"] == value["pathways"][2]["explanation"]
    assert value["diagnostics"]["hits"] == [{"pid": 1, "score": .7}]
    assert [json.loads(p["llm_input"]) for p in value["diagnostics"]["retrieved_pathways"]] == value["pathways"]
    evidence.validate_projection(value, owner, source)


@pytest.mark.parametrize("tamper", ["value", "explanation", "fact_reference", "missing_support", "foreign_path", "duplicate", "catalogue"])
def test_corrupt_rich_package_is_rejected(tamper):
    value, source, owner = package()
    if tamper == "value": value["profile_facts"][1]["value"] = "ample"
    elif tamper == "explanation": value["pathways"][0]["explanation"] = "Other person's explanation"
    elif tamper == "fact_reference": value["pathways"][0]["profile_fact_ids"] = ["V99"]
    elif tamper == "missing_support": value["profile_facts"].pop()
    elif tamper == "foreign_path": value["pathways"][0]["id"] = "P999"
    elif tamper == "duplicate": value["pathways"].append(value["pathways"][0])
    else: value["catalogue"]["P1"]["source"]["explanation"] = "different"
    with pytest.raises(ValueError): evidence.validate_projection(value, owner, source)


def test_legacy_projection_is_unchanged_and_empty_sources_work():
    value, source, owner = package(enriched=False)
    assert value["profile_facts"] == [{"id": "V2", "field": "mobility", "value": "able", "role": "direct_candidate"}]
    assert all(set(p) == {"id", "mechanism", "label"} for p in value["pathways"])
    assert all("explanation" not in c["source"] for c in value["catalogue"].values())
    assert evidence.project(owner, source, [], [], {}, enriched=True)["pathways"] == []


def test_missing_explanation_is_allowed_but_wrong_type_or_source_fails():
    source = source_fixture()
    del source["pathways"][0]["explanation"]
    assert package(source)[0]["pathways"][0]["explanation"] == ""
    source["pathways"][0]["explanation"] = {"unsupported": "shape"}
    with pytest.raises(ValueError, match="source text"): package(source)
    source = source_fixture(); path = enumerate_pathways(source["pathways"])[0]
    path["reasoning"] = "foreign"
    with pytest.raises(ValueError, match="does not match"): evidence.explanation_for(path, source)


@pytest.mark.parametrize("change", ["version", "extra", "missing_type", "text", "text_hash", "bundle_hash", "missing_bundle"])
def test_frozen_policy_rejects_partial_or_corrupt_contracts(change):
    request = {"evidence_context_version": policy.EVIDENCE_VERSION, "responder_policy": policy.freeze_responder()}
    bundle = request["responder_policy"]
    if change == "version": request["evidence_context_version"] = "future"
    elif change == "extra": bundle["extra"] = True
    elif change == "missing_type": bundle["prompts"].pop("free_text")
    elif change == "text": bundle["prompts"]["single_choice"]["text"] += "changed"
    elif change == "text_hash": bundle["prompts"]["single_choice"]["sha256"] = "bad"
    elif change == "bundle_hash": bundle["fingerprint"] = "bad"
    else: request.pop("responder_policy")
    with pytest.raises(ValueError): policy.validate_request(request)


def test_frozen_text_survives_code_change_and_legacy_prompt_remains_exact(monkeypatch):
    frozen = policy.freeze_responder()
    before = policy.system_for(QUESTIONS[0], frozen)
    monkeypatch.setattr(prompts, "RESPONDER", "a later code revision")
    assert policy.system_for(QUESTIONS[0], frozen) == before
    assert policy.system_for(QUESTIONS[0], None) == legacy_prompts.responder_system(QUESTIONS[0])
    assert "explicitly stored belief" in before and "necessary fact or condition" in before
    assert policy.validate_request({}) is False
    with pytest.raises(ValueError): policy.validate_request({"responder_policy": frozen})
    for item in prompts.inference_examples():
        assert item["output"]["evidence_chain"]


def enrich_fixture(f):
    request = f.store.input()
    for source in request["agents"]:
        source["variable_names"].append("budget")
        source["profile"]["budget"] = f"limited-private-{source['agent_id']}"
        source["pathways"] = [{"kind": "edge", "source_var": "constraint", "target_var": "budget",
                               "mechanism": f"Mechanism private-{source['agent_id']}",
                               "explanation": f"Budget supports this constraint private-{source['agent_id']}"}]
        source.pop("fingerprint"); source["fingerprint"] = json_fingerprint(source)
    rewrite_request(f, request)


def test_real_calls_prepared_context_and_saved_results_use_identical_rich_evidence(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2)
    enrich_fixture(f); f.approve(); f.run()
    assert f.store.state()["status"] == "completed"
    for aid in f.ids:
        prepared = read_preparation_manifest(f.store, aid)
        record = f.store.agent(aid)
        for unit in record["answers"]:
            qid = unit["question"]["question_id"]
            saved = f.store.objects.read(prepared["stages"]["evidence:" + qid])["payload"]
            assert saved["schema_version"] == preparation.EVIDENCE_VERSION
            assert saved["identity"]["policy"]["responder_policy_fingerprint"] == f.store.input()["responder_policy"]["fingerprint"]
            payload = next(p for owner, role, p in f.payloads if owner == aid and role == "responder" and p["current_question"]["question_id"] == qid)
            assert payload["pathways"] == saved["evidence"]["pathways"]
            assert payload["profile_facts"] == saved["evidence"]["profile_facts"]
            assert {k:v for k,v in unit["catalogue"].items() if v["family"] != "L"} == saved["evidence"]["catalogue"]
            assert len(payload["profile_facts"]) == 2
            assert len(payload.get("answer_ledger", [])) == unit["question_index"]
        assert interactions(record)[0]["candidate_pathways"][0]["explanation"].endswith(f"private-{aid}")
    view = f.store.view()
    assert all(r["used_pathways"][0]["explanation"] for r in survey_rows(view))
    assert b"explanation" in export_csv(view)


@pytest.mark.parametrize("batched", [False, True])
def test_unversioned_requests_and_retries_keep_pre_fix_behavior(tmp_path, monkeypatch, batched):
    f = Fixture(tmp_path, monkeypatch, count=1, batched=batched, enriched=False)
    enrich_fixture(f); f.approve()
    f.fail = ("owner0", "follow"); f.run()
    assert f.store.state()["status"] == "failed"
    before = f.store.agent("owner0")["answers"][0]
    monkeypatch.setattr(prompts, "RESPONDER", "future installed prompt")
    f.fail = None; retry(f)
    assert f.store.state()["status"] == "completed"
    assert f.store.agent("owner0")["answers"][0] == before
    assert "evidence_context_version" not in f.store.input()
    for aid, role, payload in f.payloads:
        if role == "responder":
            assert len(payload["profile_facts"]) == 1
            assert "explanation" not in payload["pathways"][0]


def test_new_retry_uses_frozen_prompt_and_saved_rich_packages(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1); enrich_fixture(f); f.approve()
    f.fail = ("owner0", "follow"); f.run()
    before = copy.deepcopy(read_preparation_manifest(f.store, "owner0")["stages"])
    first = f.store.agent("owner0")["answers"][0]
    expected = f.store.input()["responder_policy"]
    monkeypatch.setattr(prompts, "RESPONDER", "future installed prompt")
    original = f.dependencies
    def deps(aid, callback):
        value = original(aid, callback); wrapped = value.chat_client.generate
        def capture(text, **kwargs):
            payload = json.JSONDecoder().raw_decode(text)[0]
            assert kwargs["system_message"] == policy.system_for(payload["current_question"], expected)
            return wrapped(text, **kwargs)
        value.chat_client.generate = capture
        return value
    f.dependencies = deps; f.fail = None; retry(f)
    assert f.store.state()["status"] == "completed"
    assert read_preparation_manifest(f.store, "owner0")["stages"] == before
    assert f.store.agent("owner0")["answers"][0] == first


def test_incompatible_context_is_rejected_before_provider_call(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1); f.approve(); f.fail = ("owner0", "start"); f.run()
    manifest = json.loads(manifest_path(f.store, "owner0").read_text())
    context = f.store.objects.read(manifest["stages"]["context"])
    context["payload"]["policy"]["responder_policy_fingerprint"] = "wrong"
    manifest["stages"]["context"] = f.store.objects.put(context)
    atomic_write_json(manifest_path(f.store, "owner0"), manifest)
    before = len(f.calls); f.fail = None; retry(f)
    assert f.store.state()["status"] == "failed" and len(f.calls) == before
    assert "context policy" in f.store.agent("owner0")["error"]


def test_population_pathway_grouping_ignores_agent_local_fact_aliases(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2); enrich_fixture(f); f.approve(); f.run()
    view = f.store.view()
    for index, record in enumerate(view["agents"].values()):
        path = record["answers"][0]["catalogue"]["P1"]["source"]
        path["reasoning"] = "Same mechanism"
        path["explanation"] = "Same explanation"
        path["profile_fact_ids"] = [f"V{index + 1}"]
    rows = question_results(view, "start")["pathway_usage"]
    assert len(rows) == 1 and rows[0]["respondents"] == 2
    assert "profile_fact_ids" not in rows[0]


def test_comparison_reserves_each_provider_slot_once_even_after_failure(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "fixtures"))
    import survey_evidence_comparison as comparison
    source = source_fixture()
    sample = comparison.case("fact", QUESTIONS[0], source, [{"domain": "budget", "role": "context"}],
                             enumerate_pathways(source["pathways"]), options=["C"])
    manifest = {"fingerprint": "fixed", "systems": {"current": {"single_choice": "fixed prompt"}},
                "descriptor": {"provider": "openrouter", "model": "fixture", "request_kwargs": {}}}
    calls = []
    class Provider:
        url = "https://example.invalid"
        def __init__(self, *args, **kwargs): pass
        def _payload(self, *args, **kwargs): return {}, 1
        def _headers(self): return {}
    def post(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("simulated transport failure")
    monkeypatch.setattr(comparison, "MemoryPathwayOpenRouterProvider", Provider)
    monkeypatch.setattr(comparison.requests, "post", post)
    slot = ("01-case-current_short", sample, "current_short", 0)
    comparison.run_slot(tmp_path, manifest, {}, slot)
    comparison.run_slot(tmp_path, manifest, {}, slot)
    assert len(calls) == 1 and calls[0]["allow_redirects"] is False
    assert len(comparison.slots({"cases": [sample] * 6})) == comparison.MAX_CALLS == 48
