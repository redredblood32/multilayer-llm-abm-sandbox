"""Headless execution of parallel structures.

Every run goes through ``api.start_simulation_run`` and the real detached
worker (scripted provider boundary only): the two-group walkthrough, six-peer
capacity, rejected designs, and a legacy plan without structures.
Interrupt/Continue qualification lives in ``test_structures_phase1_continue``.
"""
from __future__ import annotations

import copy
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import route, walkthrough_plan, wide_plan  # noqa: E402
from test_structures_phase1_continue import _continuable, _dispatches, _peak, headless_run  # noqa: E402


def test_cp10_two_group_walkthrough(tmp_path):
    run = headless_run(tmp_path, _continuable(walkthrough_plan(ticks=2, max_in_flight=2)), "none")
    trace = run["final"]["trace"]
    for tick in (1, 2):
        order = [(e["event"], e.get("structure_id") or e.get("step_id")) for e in trace
                 if e["event"] in {"section_enter", "section_exit", "structure_enter", "structure_exit"}
                 and (e.get("visit_key") or e.get("section_key") or "").startswith(f"dp1/t{tick}/")]
        assert order[:2] == [("section_enter", "parallel_structures"), ("structure_enter", "S1")]
        assert Counter(order) == Counter({
            ("section_enter", "parallel_structures"): 1, ("section_exit", "parallel_structures"): 1,
            ("section_enter", "second_group"): 1, ("section_exit", "second_group"): 1,
            **{(kind, sid): 1 for sid in ("S1", "S2", "S3", "S4")
               for kind in ("structure_enter", "structure_exit")}})
        assert order.index(("section_exit", "parallel_structures")) < order.index(("section_enter", "second_group"))
    landings = Counter((e["sender"], e["receiver"]) for e in run["events"] if e["kind"] == "landing")
    assert landings == Counter({("E3", "E4"): 2, ("E5", "E6"): 2, ("E6", "E1"): 2})
    owners = {e["element_id"]: e["element_owner"] for e in trace if e["event"] == "element_action"}
    assert owners["'E1'"] == "Outside" and owners["'E3'"] == "S1" and owners["'E6'"] == "S2"
    capacity = run["final"]["capacity"]
    assert capacity["max_running_engine_operations"] == 1
    assert capacity["peak_in_flight"] <= 2 and _peak(run["events"], run["pids"][0]) <= 2
    assert {request["attempts"] for request in run["ledger"]["requests"]} == {1}


@pytest.mark.parametrize("provider, expected_peak", [("openrouter", 6), ("ollama", 4)])
def test_cp10_six_peer_capacity(tmp_path, provider, expected_peak):
    run = headless_run(tmp_path, _continuable(wide_plan(6, max_in_flight=6)), "hold_peak",
                       provider=provider, peak=expected_peak)
    capacity = run["final"]["capacity"]
    assert _peak(run["events"], run["pids"][0]) == expected_peak
    assert capacity["peak_in_flight"] == capacity["peak_in_flight_by_provider"][provider] == expected_peak
    assert capacity["effective_provider_limits"][provider] == expected_peak
    assert capacity["requested_max_in_flight_llm_calls"] == 6
    assert capacity["calls_that_waited_for_capacity"] == 6 - expected_peak
    assert sum(_dispatches(run["events"]).values()) == capacity["admitted_calls"] == 6


@pytest.mark.parametrize("mutate, message", [
    (lambda p: p["structures"]["S2"]["element_ids"].append("E3"), "owned by both 'S1' and 'S2'"),
    (lambda p: p["network"]["signaling_payload_batch"].append(route("E4", "E6")), "direct interaction between peer"),
    (lambda p: p["run_config"]["structure_execution"].update(max_in_flight_llm_calls=0), "positive integer"),
])
def test_cp10_rejected_designs_fail_before_any_provider_call(tmp_path, mutate, message):
    plan = _continuable(walkthrough_plan(max_in_flight=2))
    mutate(plan)
    try:
        run = headless_run(tmp_path, plan, "none", expect="failed")
    except (ValueError, RuntimeError) as exc:      # rejected while freezing the input
        assert message in str(exc)
        return
    assert message in run["log"] or message in str(run["state"].error)
    assert not [event for event in run["events"] if event["kind"] == "dispatch"]


def test_cp10_legacy_plan_without_structures_is_unchanged(tmp_path):
    plan = _continuable(walkthrough_plan(max_in_flight=None))
    plan.pop("structures")
    plan["run_config"]["execution_plan"] = [
        {"step_id": "all", "type": "element_cycle", "element_ids": [f"E{i}" for i in range(1, 9)],
         "action": "dock_and_send"}]
    run = headless_run(tmp_path, plan, "none")
    capacity = run["final"]["capacity"]
    assert capacity["enabled"] is False and capacity["sections"] == [] and run["final"]["trace"] == []
    assert "structure_execution" not in run["report"]["run_summary"] or \
        run["report"]["run_summary"]["structure_execution"]["enabled"] is False
    assert _peak(run["events"], run["pids"][0]) == 1                     # legacy path stays sequential
    landings = Counter((e["sender"], e["receiver"]) for e in run["events"] if e["kind"] == "landing")
    assert landings == Counter({("E3", "E4"): 1, ("E5", "E6"): 1, ("E6", "E1"): 1})
