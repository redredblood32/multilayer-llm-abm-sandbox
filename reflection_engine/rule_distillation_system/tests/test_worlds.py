"""Parallel worlds: the same citizens copied into several declared conditions (layout within_person)."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reflection_engine.rule_distillation_system import run_rule_distillation, worlds as parallel
from reflection_engine.rule_distillation_system.cohort_design import freeze, preview
from reflection_engine.rule_distillation_system.cohorts import CONTROLS
from reflection_engine.rule_distillation_system.inference.permutations import (
    exchange, matched_blocks, null_histogram, test as permutations_test)
from reflection_engine.rule_distillation_system.models import validation
from reflection_engine.rule_distillation_system.pipeline import Sample, prepare_run
from reflection_engine.rule_distillation_system.settings import Study
from reflection_engine.rule_distillation_system.tests.toy import fixture

NAMES = {"Citizen": "Control", "Citizen__copy__1": "Treatment 1", "Citizen__copy__2": "Treatment 2"}


def three_worlds(answer=None, names=NAMES):
    """24 citizens in three worlds. By default every third citizen switches to E in Treatment 2.

    `answer(world, citizen)` overrides each answer: world 0 is the control, 1 and 2 the copies."""
    source, study = fixture()
    base = list(source["agents"])
    for n in (1, 2):
        for agent in base:
            copy = deepcopy(agent)
            copy["agent_id"] = f"c{n}-{agent['agent_id']}"
            copy["agent_type"] = f"Citizen__copy__{n}"
            copy["decisions"][0]["decision_context_id"] += f"-c{n}"
            if answer is None and n == 2 and agent["agent_id"] % 3 == 0:
                copy["decisions"][0]["tasks"][0]["answer"] = dict(key="E", label="E", raw="E")
            source["agents"].append(copy)
    if answer is not None:
        for agent in source["agents"]:
            world = int(str(agent["agent_id"])[1]) if str(agent["agent_id"]).startswith("c") else 0
            citizen = int(str(agent["agent_id"]).split("-")[-1])
            key = answer(world, citizen)
            agent["decisions"][0]["tasks"][0]["answer"] = dict(key=key, label=key, raw=key)
    scan = parallel.scan(source)
    study = replace(study, **parallel.build_study(scan["agents"], "Citizen", names))
    return source, study, scan


def matched_design_test(source, study, permutations=199, seed=0):
    """The worker's design test on version 2 (menu) rows, through the matched-block path."""
    study = replace(study, settings=replace(study.settings, permutations=permutations,
                                            topup_permutations=permutations, seed=seed))
    decision = next(d for d in prepare_run(source, study, [], controls=CONTROLS).decisions if "worlds" in d.meta)
    assert "menu_card_id" in decision.meta
    s = Sample(decision.rows, decision.meta["options"], study)
    return permutations_test("design", s.model("D"), s.y, s.k, s.arm, s.person, s.fold, study.settings,
                             np.random.default_rng(seed), layout=study.layout, base=s.model("0"), rows=s.rows)


def row(person, arm, choice, context=(1, "T1"), agent=None):
    return SimpleNamespace(person=person, arm=arm, choice=choice, context=context, agent=agent or f"{arm}-{person}")


def test_within_person_needs_declared_worlds():
    with pytest.raises(ValueError, match="arm assignment"):
        Study(layout="within_person")
    with pytest.raises(ValueError, match="assignment unit"):
        Study(assignments=({"agent_id": 1, "arm": "a"},))
    assert Study(layout="within_person", colour_is_design=True).layout == "within_person"
    assert Study(layout="within_person", assignments=({"agent_id": 1, "arm": "a"},)).assignments


def test_build_study_orders_the_control_first_and_validates_names():
    source, study, scan = three_worlds()
    assert [g["persons"] for g in scan["groups"]] == [24, 24, 24]
    assert parallel.world_order(study) == ["Control", "Treatment 1", "Treatment 2"]
    assert study.type_groups == {"Citizen__copy__1": "Citizen", "Citizen__copy__2": "Citizen"}
    assert parallel.roster_counts(study) == {"Control": 24, "Treatment 1": 24, "Treatment 2": 24}
    for control, names, message in [
            ("Citizen", {"Citizen": "A", "Citizen__copy__1": "A"}, "distinct"),
            ("Citizen", {"Citizen": "A", "Citizen__copy__1": "Citizen__copy__2"}, "distinct"),
            ("Citizen", {"Citizen": "A", "Citizen__copy__1": " "}, "name"),
            ("Citizen", {"Citizen": "A"}, "two worlds"),
            ("Citizen__copy__2", {"Citizen": "A", "Citizen__copy__1": "B"}, "control")]:
        with pytest.raises(ValueError, match=message):
            parallel.build_study(scan["agents"], control, names)
    # A group left out of the worlds keeps its own type as a one-world arm and stays out of the merge.
    two = parallel.build_study(scan["agents"], "Citizen", {"Citizen": "C", "Citizen__copy__1": "T"},
                               external_senders=["broadcast"])
    assert list(dict.fromkeys(a["arm"] for a in two["assignments"])) == ["C", "T", "Citizen__copy__2"]
    assert two["type_groups"] == {"Citizen__copy__1": "Citizen"}
    assert two["sender_kinds"] == {"broadcast": parallel.EXTERNAL_SENDER_KIND}


def test_switch_counts_direction_and_persons_per_option():
    rows = [row("a", "C", "S"), row("a", "T", "E"), row("a", "U", "E"),
            row("b", "C", "S"), row("b", "T", "S"), row("b", "U", "E"),
            row("c", "C", "E"), row("c", "T", "S"),
            row("d", "C", "S"), row("d", "T", "S"), row("d", "T", "E", agent="dup"),
            row("e", "C", "S", context=(2, "T1")), row("e", "T", "E", context=(3, "T1"))]
    missing = [{"arm": "U", "observation_id": "c-U"}]
    summary = parallel.world_summary(rows, missing, ["E", "S"], ["C", "T", "U"], {"C": 5, "T": 5, "U": 5})
    assert [(w["world"], w["reached"], w["answered"], w["persons"]) for w in summary["worlds"]] == [
        ("C", 5, 5, 5), ("T", 6, 6, 5), ("U", 3, 2, 2)]
    assert summary["worlds"][1]["option_counts"] == {"E": 3, "S": 3}
    assert summary["worlds"][1]["option_persons"] == {"E": 3, "S": 3}
    pairs = {tuple(p["worlds"]): p for p in summary["pairs"]}
    # d answered twice in T and is left out; e answered at different decision points and is not matched.
    ct = pairs[("C", "T")]
    assert (ct["matched"], ct["same"], ct["switched"]) == (3, 1, 2)
    assert ct["transitions"] == [[0, 1], [1, 1]]
    assert ct["moves"] == [{"from": "E", "to": "S", "n": 1}, {"from": "S", "to": "E", "n": 1}]
    assert pairs[("C", "U")]["moves"] == [{"from": "S", "to": "E", "n": 2}]
    assert pairs[("T", "U")]["switched"] == 1
    assert summary["duplicates"] == [["d", "T", [1, "T1"], 2]]
    assert summary["in_all_worlds"] == 2
    assert summary["option_persons"] == {"E": 5, "S": 5}
    assert (summary["persons"], summary["answers"]) == (5, 13)


def test_matching_flags_missing_duplicate_and_conflicting_identities():
    agents = [dict(agent_id=1, agent_type="Citizen", person="p1", arm="C", assigned=True, task_persons=set()),
              dict(agent_id=2, agent_type="Citizen", person="p2", arm="C", assigned=True, task_persons={"px"}),
              dict(agent_id=3, agent_type="Citizen", person=None, arm="C", assigned=True, task_persons=set()),
              dict(agent_id=4, agent_type="Citizen__copy__1", person="p1", arm="T", assigned=True, task_persons=set()),
              dict(agent_id=5, agent_type="Citizen__copy__1", person="p1", arm="T", assigned=True, task_persons=set()),
              dict(agent_id=6, agent_type="Citizen__copy__1", person="p9", arm=None, assigned=False, task_persons=set())]
    checks = parallel.matching(agents, ["C", "T"])
    assert checks["matched_all"] == 0 and checks["persons"] == 2
    assert checks["partial"] == [{"person": "p2", "worlds": ["C"]}]
    assert checks["duplicates"] == [{"world": "T", "person": "p1", "agents": [4, 5]}]
    assert checks["missing_person"] == [3]
    assert checks["person_conflicts"] == [{"agent_id": 2, "person": "p2", "task_persons": ["px"]}]
    assert not checks["ok"]
    study = Study(layout="within_person", type_groups={"Citizen__copy__1": "Citizen"},
                  assignments=tuple(dict(agent_id=a["agent_id"], arm=a["arm"]) for a in agents if a["arm"]))
    design = parallel.design_checks(agents, study)
    assert design["unassigned_agents"] == [6] and design["control"] == "C"
    assert design["control_is_common_type"] and not design["ok"]


def test_three_world_exchange_moves_worlds_only_within_a_person():
    source, study, _ = three_worlds()
    decision = prepare_run(source, study, [], controls=CONTROLS).decisions[0]
    rows = decision.rows
    assert len(rows) == 72 and len({r.person for r in rows}) == 24
    groups = matched_blocks(rows, design=True, within=True)
    assert len(groups) == 24 and all(len(g) == 3 for g in groups)
    arm = np.array([r.arm for r in rows])
    person = np.array([r.person for r in rows])
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(50):
        order = exchange(groups, len(rows), rng)
        assert np.array_equal(person[order], person)
        for p in set(person):
            assert sorted(arm[order][person == p]) == ["Control", "Treatment 1", "Treatment 2"]
        seen.add(tuple(arm[order][person == "person03"]))
    assert len(seen) > 1
    # A citizen missing from one world keeps fewer, still matched, worlds; a lone answer is not exchanged.
    partial = [r for r in rows if not (r.person == "person01" and r.arm != "Control")
               and not (r.person == "person02" and r.arm == "Treatment 2")]
    sizes = {rows_[0]: len(g) for g in matched_blocks(partial, design=True, within=True)
             for rows_ in [[partial[i].person for i in g.ravel()]]}
    assert "person01" not in sizes and sizes["person02"] == 2 and sizes["person03"] == 3


def test_three_world_result_folds_rows_and_worlds_block():
    source, study, _ = three_worlds()
    catalog = preview(source, study, CONTROLS, version=1)
    assert catalog["worlds"]["ok"] and catalog["worlds"]["matched_all"] == 24
    cid, group = next(iter(catalog["cohorts"].items()))
    assert [(w["world"], w["answered"]) for w in group["worlds"]["worlds"]] == [
        ("Control", 24), ("Treatment 1", 24), ("Treatment 2", 24)]
    result = run_rule_distillation(source, design=freeze(catalog, [cid]))
    assert result["provenance"]["design_checks"]["ok"]
    models = result["analysis_by_cohort"][cid]["models"]
    reference = None
    for name, model in models.items():
        records = sorted((r["observation_id"], r["person"], r["fold"]) for r in model["predictions"])
        # Every model scores the same answers in the same person folds.
        reference = reference or records
        assert records == reference, name
        fold_of = defaultdict(set)
        for _, person, fold in records:
            fold_of[person].add(fold)
        # Fold isolation: all of a citizen's worlds sit in one fold, so no world of a held-out citizen trains.
        assert all(len(f) == 1 for f in fold_of.values()), name
    card = result["cards"][0]
    pairs = {tuple(p["worlds"]): p for p in card["worlds"]["pairs"]}
    assert pairs[("Control", "Treatment 2")]["moves"] == [{"from": "S", "to": "E", "n": 7}]
    assert pairs[("Control", "Treatment 1")]["switched"] == 0
    assert "worlds" not in card["decision"]
    tested = {k: v for k, v in card["tests"].items() if isinstance(v, dict) and v.get("answers")}
    assert {v["answers"] for v in tested.values()} == {72} and {v["persons"] for v in tested.values()} == {24}


def test_arm_free_studies_publish_no_worlds():
    source, study = fixture()
    plain = replace(study, layout="none", assignments=())
    catalog = preview(source, plain, CONTROLS, version=1)
    assert "worlds" not in catalog
    assert all("worlds" not in g for g in catalog["cohorts"].values())
    result = run_rule_distillation(source, design=freeze(catalog, list(catalog["cohorts"])))
    assert "design_checks" not in result["provenance"]
    assert all("worlds" not in card for card in result["cards"])


def test_undeclared_groups_are_not_worlds():
    """Two of three groups declared: the third keeps its own analysis and never shows as a 0-answer world."""
    source, study, _ = three_worlds(names={"Citizen": "Control", "Citizen__copy__1": "Treatment 1"})
    catalog = preview(source, study, CONTROLS)
    assert catalog["worlds"]["worlds"] == ["Control", "Treatment 1"] and catalog["worlds"]["ok"]
    assert set(catalog["worlds"]["roster"]) == {"Control", "Treatment 1"}
    menus = [(g["criteria"]["agent_type"], m) for g in catalog["cohorts"].values() for m in g["menus"].values()]
    merged = [m for t, m in menus if t == "Citizen"]
    assert len(merged) == 1 and merged[0]["worlds"]["order"] == ["Control", "Treatment 1"]
    assert merged[0]["worlds"]["in_all_worlds"] == 24
    assert [(w["world"], w["answered"]) for w in merged[0]["worlds"]["worlds"]] == [("Control", 24), ("Treatment 1", 24)]
    left_out = [m for t, m in menus if t == "Citizen__copy__2"]
    assert len(left_out) == 1 and "worlds" not in left_out[0]


def test_matched_design_test_finds_a_planted_world_effect():
    # Control as in the toy (11 E, 13 S); everyone evacuates in Treatment 1 and stays in Treatment 2.
    original = {i: c for i, _, _, _, _, c in __import__(
        "reflection_engine.rule_distillation_system.tests.toy", fromlist=["RAW"]).RAW}
    source, study, _ = three_worlds(lambda world, citizen: original[citizen] if world == 0 else "ES"[world - 1])
    result = matched_design_test(source, study)
    assert result["p"] <= .05 and result["observed"] < .45


def test_matched_design_test_is_calibrated_without_a_world_effect():
    """Choices drawn independently of the world: p should spread over (0, 1), not pile up below 0.05."""
    ps = []
    for seed in range(6):
        draws = np.random.default_rng(100 + seed).random((3, 25))
        source, study, _ = three_worlds(lambda world, citizen: "E" if draws[world, citizen] < .5 else "S")
        ps.append(matched_design_test(source, study, permutations=99, seed=seed)["p"])
    assert sum(p <= .05 for p in ps) <= 1, ps
    assert .2 < float(np.mean(ps)) < .8, ps


def test_real_fold_builder_keeps_every_world_of_a_citizen_out_of_training(monkeypatch):
    source, study, _ = three_worlds()
    decision = next(d for d in prepare_run(source, study, [], controls=CONTROLS).decisions if "worlds" in d.meta)
    rows = decision.rows
    person = np.array([r.person for r in rows])
    seen, original = [], validation.fit

    def recording_fit(B, Y, arm, train, use_arms, persons=None):
        seen.append(train.copy())
        return original(B, Y, arm, train, use_arms, persons)
    monkeypatch.setattr(validation, "fit", recording_fit)
    s = Sample(rows, decision.meta["options"], study)
    s.model("D"), s.model("0")
    permutations_test("design", s.model("D"), s.y, s.k, s.arm, s.person, s.fold, study.settings,
                      np.random.default_rng(1), layout=study.layout, base=s.model("0"), rows=s.rows)
    held_out = [train for train in seen if not train.all()]
    assert len(held_out) >= 2 * 10
    for train in held_out:
        # No citizen has an answer on both sides of a training mask, in any world.
        assert not set(person[train]) & set(person[~train])
    assert all(len(set(s.fold[person == p])) == 1 for p in set(person))
    assert len(set(s.fold)) == 10  # 24 citizens > 20, so 10 person folds


def test_null_histogram_survives_floating_point_noise():
    counts, edges = null_histogram([0.3 + 1e-17 * i for i in range(50)] + [0.30000000000000004] * 5)
    assert counts.sum() == 55 and len(edges) == 2
    counts, edges = null_histogram(np.linspace(0, 1, 100))
    assert len(counts) == 30
