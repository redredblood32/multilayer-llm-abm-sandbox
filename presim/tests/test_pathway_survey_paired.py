"""Frozen input and worker admission for the shared-profile benchmark."""
from unittest.mock import patch
from uuid import UUID

import pytest

from test_pathway_survey_native import DESC, QUESTIONS, Fixture
from pre_simulation.pathway_builder.survey import api, runner
from pre_simulation.pathway_builder.survey.harness.profile_only import DESIGN_VERSION
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint, read_json_object


def test_frozen_sources_order_fingerprints_and_concurrency(tmp_path, monkeypatch):
    regular, paired, only = (Fixture(tmp_path / mode, monkeypatch, concurrency=9, respondent_design=mode)
                             for mode in ("pathway", "paired", "profile_only"))
    pathway, twins, solo = [f.store.input() for f in (regular, paired, only)]
    ids = regular.ids
    assert twins["respondent_design"] == {"version": DESIGN_VERSION, "mode": "paired",
        "arms": ["pathway", "profile_only"], "base_agent_count": 3}
    assert solo["respondent_design"] == {**twins["respondent_design"], "mode": "profile_only", "arms": ["profile_only"]}
    assert paired.store.state()["respondent_mode"] == "paired" and only.store.state()["respondent_mode"] == "profile_only"
    assert [r["concurrency"] for r in (pathway, twins, solo)] == [3, 6, 3]
    assert twins["agents"][::2] == pathway["agents"]
    assert twins["agents"][1::2] == solo["agents"]
    for aid, p, s in zip(ids, pathway["agents"], solo["agents"]):
        profile = {"constraint": f"private-{aid}"}
        expected = {"agent_id": aid, "profile": profile, "variable_names": ["constraint"],
                    "pathways": [{"kind": "pathway", "variables": ["constraint"], "reasonings": [f"Mechanism private-{aid}"]}]}
        assert p == {**expected, "fingerprint": json_fingerprint(expected)}
        baseline = {**expected, "agent_id": aid + "::profile_only", "base_agent_id": aid,
                    "harness_variant": "profile_only", "pathways": []}
        assert s == {**baseline, "fingerprint": json_fingerprint(baseline)}


def test_default_and_explicit_pathway_serialize_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_launch", lambda *args: None)
    monkeypatch.setattr(api, "uuid4", lambda: UUID(int=17))
    monkeypatch.setattr(api, "now", lambda: "2026-11-10T00:00:00Z")
    files = []
    for kwargs in ({}, {"respondent_design": "pathway"}):
        projects = PreSimulationProjectStore(tmp_path / str(len(files)))
        pid = projects.ensure_default_project().project_id
        sid = api.prepare_survey(projects, project_id=pid, completed_run_id="source_run",
            survey={"questions": QUESTIONS}, agent_count=1, concurrency=8, agent_ids=["17"],
            load_profile=lambda _: {"variable_names": ["cost"], "profile": {"cost": "high"}, "pathways": []},
            planner_descriptor=DESC, decomposition_descriptor=DESC, chat_descriptor=DESC, embedding_settings={}, **kwargs)
        store = api.get_store(projects, pid, sid)
        assert "respondent_design" not in store.input() and "respondent_mode" not in store.state()
        files.append([(store.directory / name).read_bytes() for name in ("input.json", "state.json")])
    assert files[0] == files[1]


@pytest.mark.parametrize("fault", ["version", "mode", "unknown", "arms", "count", "count_type", "missing_count",
                                    "order", "pathways", "suffix", "wrong_partner", "different_profile", "duplicate",
                                    "no_design", "null_design", "no_review", "no_policy"])
def test_reject_malformed_frozen_design_before_model_calls(tmp_path, monkeypatch, fault):
    f = Fixture(tmp_path, monkeypatch, count=2, respondent_design="paired")
    req = f.store.input()
    d, sources = req["respondent_design"], req["agents"]
    if fault == "version": d["version"] = "v99"
    elif fault == "mode": d["mode"] = "pathway"
    elif fault == "unknown": d["mode"] = "alternate"
    elif fault == "arms": d["arms"].reverse()
    elif fault == "count": d["base_agent_count"] = 1
    elif fault == "count_type": d["base_agent_count"] = 2.0
    elif fault == "missing_count": del d["base_agent_count"]
    elif fault == "order": sources[0], sources[1] = sources[1], sources[0]
    elif fault == "pathways": sources[1]["pathways"] = sources[0]["pathways"]
    elif fault == "suffix": sources[1]["agent_id"] += "x"
    elif fault == "wrong_partner": sources[1], sources[3] = sources[3], sources[1]
    elif fault == "different_profile": sources[1]["profile"]["constraint"] = "another"
    elif fault == "duplicate": sources[2:] = sources[:2]
    elif fault == "no_design": del req["respondent_design"]
    elif fault == "null_design": req["respondent_design"] = None
    elif fault == "no_review": req["require_review"] = False
    elif fault == "no_policy":
        del req["responder_policy"], req["evidence_context_version"]
    with patch.object(f.store, "input", return_value=req):
        with pytest.raises(ValueError, match="(?i)respondent"):
            runner.SurveyRuntime(f.store, read_json_object(f.store.attempt_dir() / "input.json"))


@pytest.mark.parametrize("mode,review", [("typo", True), ("paired", False), ("profile_only", False)])
def test_invalid_or_unreviewed_mode_rejected_before_project_access(mode, review):
    with pytest.raises(ValueError, match="respondent"):
        api.start_survey(None, project_id="1", completed_run_id="unused", survey={}, agent_count=1,
                         agent_ids=[], load_profile=None, planner_descriptor={}, decomposition_descriptor={},
                         chat_descriptor={}, embedding_settings={}, respondent_design=mode, _require_review=review)
