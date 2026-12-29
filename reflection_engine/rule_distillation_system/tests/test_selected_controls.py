"""Membership oracle and inference boundaries for researcher-selected cohorts."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from ..cohort_design import freeze, preview
from ..cohorts import CONTROLS
from ..inference.permutations import matched_blocks, exchange
from ..pipeline import prepare_run
from .. import run_rule_distillation
from .toy import fixture

FIELDS = ("decision_point", "routed_task_id", "action_space_id", "abm_colour", "contacted_before_decision")


def factorial():
    source, study = fixture()
    original = source["agents"][0]
    agents, grid, truth = [], [], {}
    for i, (family, dp, task, menu, colour, contact) in enumerate(product(
            ("A", "B"), (2, 3), ("move", "help"), (2, 3), ("red", "blue"), (False, True))):
        agent = deepcopy(original)
        agent.update(agent_id=i, agent_type=family)
        dc = agent["decisions"][0]
        ctx = f"decision{i}"
        dc.update(decision_point=dp, decision_context_id=ctx, memory_view=[])
        if contact:
            dc["memory_view"].append(dict(memory_id="M1", event_type="warning", direction="inbound", status="landed", decision_point=1,
                                          tick=1, source_agent_id=(i+1) % 64))
        grid.append(dict(decision_context_id=ctx, cell_state=colour))
        t = dc["tasks"][0]
        t.update(title=task, answer_slot_id=task)
        t["answer_slot_basis"]["authored_item_id"] = task
        if menu == 3:
            t["outcome_contract"]["options"].append(dict(key="W", label="Wait"))
        truth[ctx + "::T1"] = (family, dp, task, menu, colour, contact)
        agents.append(agent)
    source.update(agents=agents, simulation_context=dict(grid_state_table=grid))
    return source, replace(study, layout="none", assignments=()), truth


def test_all_32_exact_partitions():
    source, study, truth = factorial()
    for mask in product((False, True), repeat=5):
        controls = dict(CONTROLS, **dict(zip(FIELDS, mask)))
        cat = preview(source, study, controls)
        expected = defaultdict(set)
        for oid, (family, *values) in truth.items():
            expected[(family, *(v for enabled, v in zip(mask, values) if enabled))].add(oid)
        actual = [frozenset(p["completed_ids"]) for p in cat["cohorts"].values()]
        assert sorted(map(sorted, actual)) == sorted(map(sorted, expected.values())), mask
        for parent in cat["cohorts"].values():
            ids = [oid for menu in parent["menus"].values() for oid in menu["completed_ids"]]
            assert sorted(ids) == parent["completed_ids"]


def test_menu_gate_distribution_and_worker_verification():
    source, study = fixture()
    for a in source["agents"][-3:]:
        t = a["decisions"][0]["tasks"][0]
        t["outcome_contract"] = deepcopy(t["outcome_contract"])
        t["outcome_contract"]["options"].append(dict(key="W", label="Wait"))
    cat = preview(source, study, dict(CONTROLS, action_space_id=False))
    assert cat["summary"]["cohorts"] == 1 and cat["summary"]["eligible_menus"] == 1
    parent, = cat["cohorts"].values()
    small, large = sorted(parent["menus"].values(), key=lambda g: g["answers"])
    assert small["answers"] == 3 and large["answers"] == 21
    assert next(o for o in small["distribution"] if o["key"] == "W") == dict(key="W", label="Wait", count=0, share=0)
    assert sum(o["share"] for o in large["distribution"]) == pytest.approx(1)
    assert len({v["task_key"] for m in (small, large) for v in m["observation_context"].values()}) == 1
    routes = {v["routed_task_id"] for m in (small, large) for v in m["observation_context"].values()}
    assert len(routes) == 2
    result = run_rule_distillation(source, design=freeze(cat, cat["cohorts"]))
    assert {c["status"] for c in result["cards"]} == {"analysed", "counts_only"}
    for level in (parent, small):
        oid = level["completed_ids"].pop()
        with pytest.raises(ValueError, match="frozen preview"):
            prepare_run(source, study, [], design=freeze(cat, cat["cohorts"]))
        level["completed_ids"].append(oid)


def test_repeated_decisions_and_person_schedules():
    source, study = fixture()
    for agent in source["agents"]:
        original = agent["decisions"][0]
        later = deepcopy(original)
        later.update(decision_point=3, decision_context_id="later-"+original["decision_context_id"])
        agent["decisions"].append(later)
    controls = dict(CONTROLS, decision_point=False)
    catalog = preview(source, study, controls)
    design = freeze(catalog, catalog["cohorts"])
    decision, = prepare_run(source, study, [], design=design).decisions
    rows = decision.rows
    assert decision.meta["answers"] == 48 and decision.meta["persons"] == 24
    blocks = matched_blocks(rows)
    order = exchange(blocks, len(rows), np.random.default_rng(12))
    partners = defaultdict(set)
    for dest, i in zip(rows, order):
        src = rows[i]
        assert (dest.context, dest.arm) == (src.context, src.arm)
        partners[dest.person].add(src.person)
    assert all(len(v) == 1 for v in partners.values()) and len(set(order)) == 48
    assert matched_blocks(rows, list(range(48))) == []
    result = run_rule_distillation(source, design=design)
    model = result["analysis_by_cohort"][decision.meta["menu_card_id"]]["models"]["0"]
    folds = defaultdict(set)
    for pred in model["predictions"]:
        folds[pred["person"]].add(pred["fold"])
    assert len(model["predictions"]) == 48 and all(len(v) == 1 for v in folds.values())
    # Give every person a distinct timing schedule. The model is still fitted.
    for i, agent in enumerate(source["agents"]):
        agent["decisions"][-1]["decision_point"] = i + 3
    catalog = preview(source, study, controls)
    card, = run_rule_distillation(source, design=freeze(catalog, catalog["cohorts"]))["cards"]
    assert card["status"] == "analysed" and "exchangeable" in card["unavailable"]["design"]
    assert card["evidence"]["design"] == "not_testable"
    dc = source["agents"][0]["decisions"][0]
    dc["tasks"].append(deepcopy(dc["tasks"][0]))
    with pytest.raises(ValueError, match="Duplicate observation"):
        preview(source, study, controls)


def test_repeat_evidence_and_roster_are_scoped_to_the_menu():
    from .test_headless_worker import multi_cohort
    source, study = multi_cohort()
    for agent in source["agents"]:
        task = agent["decisions"][1]["tasks"][0]
        task["outcome_contract"]["options"].append(dict(key="W", label="Wait"))
    controls = dict(CONTROLS, decision_point=False, action_space_id=False)
    parent, = preview(source, study, controls)["cohorts"].values()
    roster, repeats = [], []
    for cid, menu in parent["menus"].items():
        roster.extend(dict(observation_id=oid, cohort_id=cid) for oid in menu["completed_ids"])
        repeats.append(dict(run_id="toy", cohort_id=cid, observation_id=menu["completed_ids"][0],
                       person_id="person01", kind="unchanged", choice="E", provenance=dict(mode="fresh_request",
                       original_response_id="original-"+cid, repeat_response_id="repeat-"+cid)))
    roster.append(dict(observation_id="absent", cohort_id=cid))
    study = replace(study, expected=roster)
    cat = preview(source, study, controls, repeats)
    parent, = cat["cohorts"].values()
    assert parent["missing"] == [dict(id="absent", arm=None, status="never_answered")]
    prepared = prepare_run(source, study, repeats, design=freeze(cat, cat["cohorts"]))
    for decision, scored in zip(prepared.decisions, prepared.scored):
        assert scored["n"] == 1
        assert scored["audit"][0]["observation_id"] in parent["menus"][decision.meta["menu_card_id"]]["completed_ids"]
    repeats[0]["cohort_id"] = repeats[1]["cohort_id"]
    with pytest.raises(ValueError, match="does not match"):
        preview(source, study, controls, repeats)


def test_within_person_shuffles_match_decision_schedules_and_group_copies():
    from .test_cohort_design import copies
    source, study = copies()
    for agent in source["agents"]:
        later = deepcopy(agent["decisions"][0])
        later.update(decision_point=2, decision_context_id="later-" + later["decision_context_id"])
        source["simulation_context"]["grid_state_table"].append(dict(
            decision_context_id=later["decision_context_id"],
            cell_state="red" if agent["agent_type"] == "Citizen" else "blue"))
        agent["decisions"].append(later)
    designed = replace(study, layout="within_person", colour_is_design=True)
    controls = dict(CONTROLS, decision_point=False)
    dec, = prepare_run(source, designed, [], controls=controls).decisions
    blocks = matched_blocks(dec.rows, design=True, within=True)
    shuffled = exchange(blocks, len(dec.rows), np.random.default_rng(42))
    assert len(blocks) == 24 and all(group.shape == (2, 2) for group in blocks)
    assert any(r.arm != dec.rows[i].arm for r, i in zip(dec.rows, shuffled))
    by_agent = defaultdict(set)
    for r, i in zip(dec.rows, shuffled):
        other = dec.rows[i]
        assert (r.person, r.context) == (other.person, other.context)
        by_agent[r.agent].add(other.agent)
    assert all(len(agents) == 1 for agents in by_agent.values())
