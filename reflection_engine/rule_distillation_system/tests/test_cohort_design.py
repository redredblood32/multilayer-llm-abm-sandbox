"""Frozen catalogue, comparison boundaries and grouped validation through fitting."""
from copy import deepcopy
from functools import partial
from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
from reflection_engine.rule_distillation_system import run_rule_distillation
from reflection_engine.rule_distillation_system.cohort_design import freeze, preview as versioned_preview
from reflection_engine.rule_distillation_system.cohorts import CONTROLS
from reflection_engine.rule_distillation_system.pipeline import prepare_run
from reflection_engine.rule_distillation_system.tests.toy import fixture


preview = partial(versioned_preview, version=1)


def copies():
    source, study = fixture()
    colours = []
    for a in list(source["agents"]):
        copy = deepcopy(a)
        copy["agent_id"] = f"copy-{a['agent_id']}"
        copy["agent_type"] = "Citizen__copy__1"
        copy["decisions"][0]["decision_context_id"] += "-copy"
        source["agents"].append(copy)
        for agent, colour in [(a, "blue"), (copy, "red")]:
            colours.append(dict(decision_context_id=agent["decisions"][0]["decision_context_id"], cell_state=colour))
    source["simulation_context"] = dict(grid_state_table=colours)
    # A within-person layout needs declared worlds (or colour as the arm); callers add the layout.
    study = replace(study, layout="none", assignments=(), type_groups={"Citizen__copy__1": "Citizen"})
    return source, study


def test_copy_families_splits_and_grouped_validation():
    source, study = copies()
    with patch("reflection_engine.rule_distillation_system.pipeline.analyse", side_effect=AssertionError):
        independent = preview(source, replace(study, type_groups={}), CONTROLS)
        pooled = preview(source, replace(study, layout="none"), CONTROLS)
        split = preview(source, replace(study, layout="none"), dict(CONTROLS, abm_colour=True))
        designed = replace(study, layout="within_person", colour_is_design=True)
        arms = preview(source, designed, CONTROLS)
    assert independent["summary"]["cohorts"] == 2
    assert pooled["summary"] == {"answers": 48, "persons": 24, "cohorts": 1, "pass_gate": 1}
    assert {g["criteria"]["abm_colour"] for g in split["cohorts"].values()} == {"blue", "red"}
    pooled_decision = prepare_run(source, replace(study, layout="none"), [], controls=CONTROLS).decisions[0]
    assert {r.history["colour"] for r in pooled_decision.rows} == {"blue", "red"}
    cid, group = next(iter(arms["cohorts"].items()))
    assert [(a["arm"], a["completed"], a["option_counts"]) for a in group["arms"]] == [
        ("blue", 24, {"E": 11, "S": 13}), ("red", 24, {"E": 11, "S": 13})]
    assert set(group["copies"].values()) == {24}
    design = freeze(arms, [cid])
    result = run_rule_distillation(source, design=design)
    card = result["cards"][0]
    assert result["provenance"]["cohort_design"] == design
    assert {r["answer_id"] for r in card["answers"]} == set(group["completed_ids"])
    assert card["decision"]["option_counts"] == {"E": 22, "S": 26}
    assert card["decision"]["gate_passed"] == group["gate_passed"]
    folds = {}
    for r in result["analysis_by_cohort"][cid]["models"]["0"]["predictions"]:
        assert folds.setdefault(r["person"], r["fold"]) == r["fold"]
    assert len(folds) == 24
    for selections, expected in ((list(split["cohorts"]), 2), (list(split["cohorts"])[:1], 1)):
        result = run_rule_distillation(source, design=freeze(split, selections))
        assert len(result["cards"]) == expected
        assert {c["decision"]["cohort_id"] for c in result["cards"]} == set(selections)
        assert all(c["tests"]["profile"]["family_size"] == expected for c in result["cards"])


def test_missing_single_option_and_unavailable_splits():
    source, study = copies()
    study = replace(study, layout="none")
    source["simulation_context"]["grid_state_table"].pop()
    cohort_task = source["agents"][0]["decisions"][0]["tasks"][0]
    cohort_task["outcome_contract"]["options"] = [{"key": "E", "label": "E"}]
    failed = source["agents"][1]["decisions"][0]
    failed["tasks"][0]["status"] = "failed"
    failed["memory_view"] = [dict(direction="inbound", status="landed", source_agent_id=1, tick=1, decision_point=1)]
    controls = dict(CONTROLS, abm_colour=True, contacted_before_decision=True)
    cat = preview(source, study, controls)
    assert len(cat["coverage"]) == 1 and cat["coverage"][0]["missing_enabled_fields"] == ["abm_colour"]
    groups = cat["cohorts"]
    forced = next(k for k, g in groups.items() if len(g["distribution"]) == 1)
    absent = next(k for k, g in groups.items() if g["criteria"]["contacted_before_decision"])
    assert groups[absent]["missing"] == [dict(id="ctx02::T1", arm=None, status="failed")]
    assert all(opt["count"] == 0 and opt["share"] is None for opt in groups[absent]["distribution"])
    result = run_rule_distillation(source, design=freeze(cat, [forced, absent]))
    assert all(c["status"] == "counts_only" and not c["models"]["chosen_size"] for c in result["cards"])
    assert all(c["decision"]["fit"]["reason"] for c in result["cards"])


def test_worker_recomputes_membership_and_rejects_mismatches(tmp_path):
    source, study = copies()
    api = AnalysisLaunchAPI(tmp_path)
    raw = json.dumps(source).encode()
    with pytest.raises(ValueError, match="save a decision-rule cohort design"):
        api.prepare(upload=raw, thematic=False, rules=True)
    controls = dict(CONTROLS, abm_colour=True)
    cat = api.preview_rules(version=1, upload=raw, study=study, controls=controls)
    design = freeze(cat, cat["cohorts"])
    with pytest.raises(ValueError, match="source or study"):
        api.prepare(upload=raw+b" ", thematic=False, rules=True, design=design)
    for changed in (replace(study, type_groups={}),
                    replace(study, layout="within_person", assignments=({"agent_id": 1, "arm": "red"},))):
        with pytest.raises(ValueError, match="source or study"):
            api.prepare(upload=raw, thematic=False, rules=True, design=design, study=changed)
    source_path = next((api.store.root/"uploads").glob(f"{cat['source_sha256']}.json"))
    for what in ("membership", "controls", "gate", "counts"):
        wrong = deepcopy(cat)
        group = next(iter(wrong["cohorts"].values()))
        if what == "membership":
            group["completed_ids"].pop()
        elif what == "controls":
            wrong["controls"]["abm_colour"] = False
        elif what == "gate":
            group["gate_passed"] = not group["gate_passed"]
        else:
            group["distribution"][0]["count"] += 1
        # Even a freshly sealed, internally self-consistent document cannot change the worker catalogue.
        with pytest.raises(ValueError, match="differs from the frozen preview"):
            prepare_run(source_path, study, [], design=freeze(wrong, wrong["cohorts"]))
    with pytest.raises(ValueError, match="required boundaries"):
        preview(source, study, dict(CONTROLS, action_space_id=False))
    with pytest.raises(ValueError, match="conflicting assignments"):
        preview(source, replace(study, layout="between_person", colour_is_design=True), CONTROLS)


def test_declared_copy_arms_and_eligibility_after_missing_assignments():
    source, study = copies()
    assignments = [dict(agent_id=a["agent_id"], arm=a["agent_type"]) for a in source["agents"]]
    study = replace(study, layout="within_person", assignments=assignments)
    cat = preview(source, study, CONTROLS)
    g = next(iter(cat["cohorts"].values()))
    assert g["fit"]["eligible_answers"] == 48
    assert {a["arm"]: a["completed"] for a in g["arms"]} == {"Citizen": 24, "Citizen__copy__1": 24}
    study = replace(study, assignments=assignments[:1])
    incomplete = preview(source, study, CONTROLS)
    cid, g = next(iter(incomplete["cohorts"].items()))
    assert g["gate_passed"] and g["fit"]["missing_assignment"] == 47
    assert g["fit"]["status"] == "unavailable" and g["fit"]["eligible_answers"] == 1
    result = run_rule_distillation(source, design=freeze(incomplete, [cid]))
    assert result["cards"][0]["models"]["chosen_size"] == {}
