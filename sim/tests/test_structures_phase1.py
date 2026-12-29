"""Offline parallel structure tests with scripted provider calls.

Every run uses the production processor with real Generator elements and a
disposable artifact root; only provider calls are scripted.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import (  # noqa: E402
    ScriptedProvider,
    accounting_plan,
    agent_descriptor,
    continuation_engine,
    generator,
    ledger_counts,
    make_engine,
    route,
    walkthrough_plan,
    wide_plan,
)
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime  # noqa: E402
from simulation_engine.runtime.structures import (  # noqa: E402
    DEFAULT_MAX_IN_FLIGHT_LLM_CALLS,
    StructureSectionFailure,
    ProviderCapacityController,
    StructureConfigError,
    parse_max_in_flight_llm_calls,
)

ROUTES = {"E3": "E4", "E5": "E6", "E6": "E1"}


def _processor(plan, tmp_path):
    return runtime.processor(copy.deepcopy(plan), artifact_repo_root=tmp_path, terminal_trace=False)


def _events(engine, name, **fields):
    return [
        index for index, event in enumerate(engine.structure_trace)
        if event["event"] == name and all(event.get(k) == v for k, v in fields.items())
    ]


def _record_outer_steps(engine):
    original = engine._execute_step

    def recording(step, dp, tick, step_index=None):
        engine.structure_trace.append({"event": "outer_step_start", "step_id": step.get("step_id"),
                                       "dp": dp, "tick": tick})
        try:
            return original(step=step, dp=dp, tick=tick, step_index=step_index)
        finally:
            engine.structure_trace.append({"event": "outer_step_end", "step_id": step.get("step_id"),
                                           "dp": dp, "tick": tick})

    engine._execute_step = recording


# Registry round trips and concurrency limits


def test_cp1_walkthrough_registry_round_trips_save_reload_and_headless(tmp_path, monkeypatch):
    plan = walkthrough_plan(max_in_flight=6)
    engine = _processor(plan, tmp_path / "first")
    assert engine.structure_plan.max_in_flight_llm_calls == 6
    assert [section.structure_ids for section in engine.structure_plan.sections] == [("S1", "S2"), ("S3", "S4")]
    assert [step["type"] for step in engine.execution_plan] == [
        "element_cycle", "element_cycle", "structure_section", "network_snapshot", "structure_section"]

    # Save and reload through the processor's own Step 0 artifacts.
    paths = engine._persist_step_0_plan_artifacts()
    saved = json.loads(Path(paths["canonical_path"]).read_text())
    assert saved["structures"] == plan["structures"]
    assert saved["run_config"]["structure_execution"]["max_in_flight_llm_calls"] == 6
    reloaded = _processor(saved, tmp_path / "reloaded")
    assert reloaded.structure_plan.summary() == engine.structure_plan.summary()

    # Headless launch: the frozen worker input keeps the registry and limit.
    from simulation_engine.headless import api
    from simulation_engine.headless.run_store import SimulationRunStore

    def refuse_launch(**_kwargs):
        raise OSError("launch disabled in test")

    monkeypatch.setattr(api, "launch_simulation_worker", refuse_launch)
    attempt = api.start_simulation_run(tmp_path / "runtime", tmp_path / "repo", "structures", plan)
    frozen = SimulationRunStore(api._run_dir(tmp_path / "runtime", "structures", attempt)).read_input()
    assert frozen["step_0_plan"]["structures"] == plan["structures"]
    assert frozen["step_0_plan"]["run_config"]["structure_execution"] == plan["run_config"]["structure_execution"]
    headless = _processor(frozen["step_0_plan"], tmp_path / "headless")
    assert headless.structure_plan.summary() == engine.structure_plan.summary()
    assert headless.structure_capacity.requested == 6


def test_cp1_omitted_limit_defaults_to_two(tmp_path):
    plan = walkthrough_plan(max_in_flight=None)
    engine = _processor(plan, tmp_path)
    assert engine.structure_plan.max_in_flight_llm_calls == DEFAULT_MAX_IN_FLIGHT_LLM_CALLS == 2
    plan["run_config"]["structure_execution"] = {"engine_updates": "sequential"}
    assert _processor(plan, tmp_path).structure_capacity.requested == 2


@pytest.mark.parametrize("value", [0, -1, True, False, 2.5, 6.0, "6", [6]])
def test_cp1_invalid_limits_raise_clear_errors(tmp_path, value):
    plan = walkthrough_plan(max_in_flight=2)
    plan["run_config"]["structure_execution"]["max_in_flight_llm_calls"] = value
    with pytest.raises(StructureConfigError, match="max_in_flight_llm_calls must be a positive integer"):
        _processor(plan, tmp_path)
    with pytest.raises(StructureConfigError):
        parse_max_in_flight_llm_calls({"max_in_flight_llm_calls": value})


def test_cp1_plan_without_structures_keeps_legacy_execution(tmp_path):
    plan = walkthrough_plan(max_in_flight=None, second_group=False)
    plan.pop("structures")
    plan["run_config"]["execution_plan"] = [step for step in plan["run_config"]["execution_plan"]
                                           if step["type"] != "structure_section"]
    engine = _processor(plan, tmp_path)
    assert not engine.structure_plan.enabled
    # Role callables stay exactly the materialized callables (no gate wrapper).
    marker = lambda payload: "{}"  # noqa: E731
    assert engine._continuation_wrap_role("planner", marker) is marker


# Design validation and ownership


def _with(plan, mutate):
    plan = copy.deepcopy(plan)
    mutate(plan)
    return plan


def _agents_plan():
    """S1 = {A1 (household), A2 (household)}; S2 = {A3 (business)}; later S3 = {A4 (household)}."""
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    plan["elements"] += [agent_descriptor("A1", "household"), agent_descriptor("A2", "household"),
                         agent_descriptor("A3", "business"), agent_descriptor("A4", "household")]
    plan["structures"]["S1"]["element_ids"] += ["A1", "A2"]
    plan["structures"]["S2"]["element_ids"] += ["A3"]
    plan["structures"]["S3"] = {"element_ids": ["A4"], "execution_plan": [
        {"step_id": "s3_cycle", "type": "element_cycle", "element_ids": ["A4"], "action": "dock_and_send"}]}
    plan["run_config"]["execution_plan"].append(
        {"step_id": "later_group", "type": "structure_section", "structure_ids": ["S3"]})
    return plan


@pytest.mark.parametrize("mutate, message", [
    (lambda p: p["structures"]["S2"]["element_ids"].append("E3"), "owned by both 'S1' and 'S2'"),
    (lambda p: p["run_config"]["execution_plan"][2]["structure_ids"].append("S9"), "unknown structure 'S9'"),
    (lambda p: p["run_config"]["execution_plan"][2]["structure_ids"].append("S1"), "lists structure 'S1' more than once"),
    (lambda p: p["structures"]["S1"]["execution_plan"].append(
        {"step_id": "s1_cycle", "type": "abm_push", "element_ids": ["E3"]}), "duplicate local step_id 's1_cycle'"),
    (lambda p: p["structures"]["S1"]["execution_plan"].append(
        {"step_id": "reach", "type": "element_cycle", "element_ids": ["E5"]}), "owned by 'S2'"),
    (lambda p: p["structures"]["S1"]["execution_plan"].append(
        {"step_id": "nested", "type": "structure_section", "structure_ids": ["S2"]}), "local plans support"),
    (lambda p: p["run_config"]["execution_plan"].insert(0,
        {"step_id": "outer_member", "type": "element_cycle", "element_ids": ["E3"]}), "schedule it inside"),
    (lambda p: p["structures"]["S1"]["conditional_execution"]["flows"][0]["stages"].append(
        {"generator_id": "E5"}), "directly triggers 'E5' owned by peer 'S2'"),
    (lambda p: p["network"]["signaling_payload_batch"].append(route("E4", "E6")), "direct interaction between peer"),
    (lambda p: p["structures"].update({"Outside": {"element_ids": ["E2"]}}), "reserved"),
    (lambda p: p["structures"]["S1"]["element_ids"].append("missing"), "unknown typed element ID"),
    (lambda p: p["run_config"].update(conditional_execution={"flows": [{"flow_id": "outer", "stages": [
        {"generator_id": "E1"}, {"generator_id": "E3"}]}]}), "outer flows may only target Outside"),
])
def test_cp2_rejections(tmp_path, mutate, message):
    plan = _with(walkthrough_plan(max_in_flight=2), mutate)
    with pytest.raises(StructureConfigError, match=message):
        _processor(plan, tmp_path)


def test_cp2_shared_agent_type_between_peers_is_rejected(tmp_path):
    plan = _with(_agents_plan(), lambda p: p["elements"].__setitem__(
        -2, agent_descriptor("A3", "household")))
    with pytest.raises(StructureConfigError, match="Agent type 'household' is used by both 'S1' and 'S2'"):
        _processor(plan, tmp_path)


def test_cp2_shared_agent_type_selector_in_peer_flow_is_rejected(tmp_path):
    plan = _with(_agents_plan(), lambda p: p["structures"]["S2"]["conditional_execution"]["flows"][0][
        "stages"].append({"agent_type": "household"}))
    with pytest.raises(StructureConfigError, match="selects Agent type 'household' owned by peer 'S1'"):
        _processor(plan, tmp_path)


def test_cp2_accepts_repeats_same_type_inside_one_structure_later_reuse_and_outside_target(tmp_path):
    plan = _agents_plan()
    # Repeated occurrences of one element inside a local plan.
    plan["structures"]["S1"]["execution_plan"].append(
        {"step_id": "s1_cycle_again", "type": "element_cycle", "element_ids": ["E3"]})
    # Repeated section occurrence in the outer plan.
    plan["run_config"]["execution_plan"].append(
        {"step_id": "parallel_again", "type": "structure_section", "structure_ids": ["S1", "S2"]})
    engine = _processor(plan, tmp_path)
    structure_plan = engine.structure_plan
    assert structure_plan.owner_of("A1") == structure_plan.owner_of("A2") == "S1"      # same type in S1
    assert structure_plan.owner_of("A4") == "S3"                                       # reused later, separately
    assert structure_plan.owner_of("E1") == "Outside"                                  # S2 flow targets Outside E1
    assert [s.step_id for s in structure_plan.sections] == ["parallel_structures", "later_group", "parallel_again"]


def test_cp2_selectors_resolve_within_the_owner(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    plan["run_config"]["execution_plan"] = [
        {"step_id": "all_outside", "type": "element_cycle", "action": "dock_and_send"},
        {"step_id": "parallel_structures", "type": "structure_section", "structure_ids": ["S1", "S2"]},
    ]
    plan["structures"]["S1"]["execution_plan"] = [{"step_id": "all_s1", "type": "element_cycle"}]
    provider = ScriptedProvider()
    engine = make_engine(plan, tmp_path, provider)
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    steps = report["decision_points"][1]["ticks"][1]["steps"]
    assert steps["all_outside"]["element_ids"] == ["E1", "E2"]
    assert steps["parallel_structures"]["structures"]["S1"]["local_steps"]["all_s1"]["element_ids"] == ["E3", "E4"]


# Persistent elements and visit identity


def test_cp3_persistent_structures_share_element_objects_and_keep_memory(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, decision_points=2, second_group=False)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    s1 = engine.structures["S1"]
    e3 = engine.elements["E3"]
    assert s1.elements["E3"] is e3 and s1.elements["E4"] is engine.elements["E4"]
    assert s1.plan is not s1.definition.execution_plan and s1.state["status"] == "idle"
    access_before = s1.snapshot_access.access_level("E3")
    assert access_before == engine.abm.access_level["E3"]

    # attention_required() is a pure query.
    state_before = copy.deepcopy(s1.state)
    assert s1.attention_required() is False
    assert s1.attention_required() is False
    assert s1.state == state_before

    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    assert engine.structures["S1"] is s1 and engine.elements["E3"] is e3
    assert s1.state["visits_completed"] == 2
    assert s1.state["visit_key"] == "dp2/t1/parallel_structures@3#1/S1"
    assert e3._activation_counter == 2                     # memory carried across both visits
    assert len(e3.docking_procedure) == 2
    assert provider.coordinates[("E3", "planner")] == [(1, 1), (2, 1)]
    assert provider.coordinates[("E4", "planner")] == [(1, 1), (2, 1)]
    assert s1.snapshot_access.access_level("E3") == access_before
    assert s1.snapshot_access.abm is engine.abm and s1.snapshot_access.network is engine.network_obj
    pushes = [e for e in engine.structure_trace if e["event"] == "snapshot_push" and e["owner"] == "S1"]
    assert [p["visit_key"] for p in pushes] == ["dp1/t1/parallel_structures@3#1/S1",
                                                "dp2/t1/parallel_structures@3#1/S1"]


def test_cp3_visit_identity_includes_dp_tick_occurrence_and_structure(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, decision_points=1, ticks=2)
    engine = make_engine(plan, tmp_path, ScriptedProvider(ROUTES))
    report = engine.run()
    assert report["status"] == "success"
    keys = [e["visit_key"] for e in engine.structure_trace if e["event"] == "structure_enter"]
    assert keys == [
        "dp1/t1/parallel_structures@3#1/S1", "dp1/t1/parallel_structures@3#1/S2",
        "dp1/t1/second_group@5#2/S3", "dp1/t1/second_group@5#2/S4",
        "dp1/t2/parallel_structures@3#1/S1", "dp1/t2/parallel_structures@3#1/S2",
        "dp1/t2/second_group@5#2/S3", "dp1/t2/second_group@5#2/S4",
    ]


# Section entry, completion and failure


def test_cp4_section_entry_exit_order_and_early_finisher(tmp_path):
    plan = walkthrough_plan(max_in_flight=2)
    provider = ScriptedProvider(ROUTES, delay=0.03)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    _record_outer_steps(engine)
    provider.holds[("E5", "planner")] = lambda _p: bool(_events(engine, "structure_exit", structure_id="S1"))
    provider.holds[("E8", "planner")] = lambda _p: bool(_events(engine, "structure_exit", structure_id="S3"))
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]

    order = [(e["event"], e.get("step_id") or e.get("structure_id")) for e in engine.structure_trace
             if e["event"] in {"outer_step_start", "section_enter", "section_exit", "structure_enter", "structure_exit"}]
    assert order == [
        ("outer_step_start", "outside_e1"), ("outer_step_start", "outside_e2"),
        ("outer_step_start", "parallel_structures"), ("section_enter", "parallel_structures"),
        ("structure_enter", "S1"), ("structure_enter", "S2"),
        ("structure_exit", "S1"),           # S1 finishes while S2 still waits for E5's reply
        ("structure_exit", "S2"), ("section_exit", "parallel_structures"),
        ("outer_step_start", "outside_setup"),
        ("outer_step_start", "second_group"), ("section_enter", "second_group"),
        ("structure_enter", "S3"), ("structure_enter", "S4"), ("structure_exit", "S3"),
        ("structure_exit", "S4"), ("section_exit", "second_group"),
    ]
    assert provider.index("start", "E5", "planner") < provider.index("end", "E4", "planner")
    assert engine.structure_execution_diagnostics()["sections"][0]["completion_order"] == ["S1", "S2"]


def test_cp4_inactive_participant_and_inactive_member_do_not_hold_the_section(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    engine.structures["S2"].state["active"] = False
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    section = report["decision_points"][1]["ticks"][1]["steps"]["parallel_structures"]
    assert section["participants"] == ["S1"]
    assert section["structures"]["S2"]["status"] == "inactive"
    assert not any(eid in {"E5", "E6"} for eid, _ in provider.calls())

    plan2 = walkthrough_plan(max_in_flight=2, second_group=False)
    provider2 = ScriptedProvider(ROUTES)
    engine2 = make_engine(plan2, tmp_path / "member", provider2)
    engine2.initialize()
    engine2.elements["E5"].element_active = False
    report2 = engine2.run()
    assert report2["status"] == "success"
    s2 = report2["decision_points"][1]["ticks"][1]["steps"]["parallel_structures"]["structures"]["S2"]
    assert s2["status"] == "finished"
    assert s2["local_steps"]["s2_cycle"]["element_results"]["E5"]["error"] == "element_inactive"


def test_cp4_empty_section_completes_immediately(tmp_path):
    plan = wide_plan(3, max_in_flight=2)
    for structure in plan["structures"].values():
        structure["execution_plan"] = []
    provider = ScriptedProvider()
    engine = make_engine(plan, tmp_path, provider)
    report = engine.run()
    assert report["status"] == "success"
    assert not provider.events
    assert [s["status"] for s in report["decision_points"][1]["ticks"][1]["steps"]["wide"]["structures"].values()] == ["finished"] * 3


def test_cp4_unresolved_failure_blocks_next_outside_step_and_group(tmp_path):
    plan = walkthrough_plan(max_in_flight=2)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    _record_outer_steps(engine)
    original_push = engine._step_abm_push

    def failing_push(step, dp, tick, step_index=None):
        if step["step_id"].endswith("/s1_snapshot"):
            raise RuntimeError("snapshot service unavailable")
        return original_push(step=step, dp=dp, tick=tick, step_index=step_index)

    engine._step_abm_push = failing_push
    from simulation_engine.runtime.structures import StructureSectionFailure
    with pytest.raises(StructureSectionFailure, match="did not reach its join"):
        engine.run()
    persisted = json.loads(next((tmp_path).rglob("run_report.json")).read_text())
    assert persisted["status"] == "error"
    assert persisted["run_summary"]["structure_execution"]["structures"]["S1"]["status"] == "failed"
    started = [e["step_id"] for e in engine.structure_trace if e["event"] == "outer_step_start"]
    assert started == ["outside_e1", "outside_e2", "parallel_structures"]
    assert not any(eid in {"E7", "E8"} for eid, _ in provider.calls())
    assert engine.structures["S1"].state["status"] == "failed"
    assert "snapshot service unavailable" in engine.structures["S1"].state["error"]
    assert not _events(engine, "section_exit", step_id="parallel_structures")


# Conditional routing across scopes


def test_cp5_local_flow_reaches_outside_and_returns_to_local_push(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    e1 = engine.elements["E1"]
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]

    s2 = [e for e in engine.structure_trace if e.get("owner") == "S2"]
    labels = [(e["event"], e.get("local_step_id") or e.get("element_id")) for e in s2
              if e["event"] in {"local_step_start", "element_action", "snapshot_push", "local_step_complete"}]
    assert labels == [
        ("local_step_start", "s2_cycle"),
        ("element_action", "'E5'"), ("element_action", "'E6'"), ("element_action", "'E1'"),
        ("local_step_complete", "s2_cycle"),
        ("local_step_start", "s2_snapshot"), ("snapshot_push", None), ("local_step_complete", "s2_snapshot"),
    ]
    assert len([e for e in s2 if e["event"] == "snapshot_push"]) == 1
    branch = [e for e in s2 if e["event"] == "element_action" and e["element_id"] == "'E1'"]
    assert branch[0]["element_owner"] == "Outside"
    assert engine.structure_plan.owner_of("E1") == "Outside"
    assert e1._inbound_sequence == 1                       # E6 delivered once
    assert provider.calls()[("E1", "planner")] == 2        # outer step + S2's conditional branch


def test_cp5_prohibited_peer_delivery_changes_no_recipient(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    provider = ScriptedProvider({**ROUTES, "E3": "E5"})
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    # A route added at runtime (validation rejects authored peer routes).
    engine.network_obj.network_object_landing(route("E3", "E5"))
    engine.network_obj.update_network_snapshot()
    e5 = engine.elements["E5"]
    e5_memory = json.dumps(e5.json_task.get("memory"), default=str)
    report = engine.run()
    s1 = report["decision_points"][1]["ticks"][1]["steps"]["parallel_structures"]["structures"]["S1"]
    e3_result = s1["local_steps"]["s1_cycle"]["element_results"]["E3"]
    blob = json.dumps(e3_result, default=str)
    assert "peer_delivery_prohibited" in blob
    assert e5._inbound_sequence == 0 and json.dumps(e5.json_task.get("memory"), default=str) == e5_memory
    # No conditional trigger reached E4 from the rejected delivery.
    assert provider.calls()[("E4", "planner")] == 0
    assert provider.calls()[("E5", "planner")] == 1        # only S2's own cycle


def test_cp5_runtime_peer_trigger_is_dropped(tmp_path):
    plan = _agents_plan()
    plan["structures"]["S2"]["conditional_execution"]["flows"].append(
        {"flow_id": "colour_reach", "stages": [{"generator_id": "E5"}, {"color": "red"}]})
    engine = _processor(plan, tmp_path)
    requests = [{"flow_id": "colour_reach", "stage_index": 1, "element_id": "A1", "parent_element_id": "E5"},
                {"flow_id": "colour_reach", "stage_index": 1, "element_id": "E1", "parent_element_id": "E5"}]
    kept, skipped = engine._structure_filter_conditional_requests(requests)
    assert [r["element_id"] for r in kept] == ["E1"]
    assert skipped[0]["reason"] == "structure_boundary_trigger_prohibited"


# Concurrent provider calls and sequential engine updates


def _probe_engine_operations(engine, provider):
    provider.engine_probe = lambda: (
        engine._active_section_scheduler._running
        if getattr(engine, "_active_section_scheduler", None) is not None else 0
    )


def test_cp6_provider_calls_overlap_while_engine_updates_stay_sequential(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    _probe_engine_operations(engine, provider)
    # A = S1's E3 planner, held open until S2 has sent B (E5 planner),
    # received it, and sent C (E5 responder).
    provider.holds[("E3", "planner")] = lambda p: p.started("E5", "responder")
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    a_start, a_end = provider.index("start", "E3", "planner"), provider.index("end", "E3", "planner")
    b_start, b_end = provider.index("start", "E5", "planner"), provider.index("end", "E5", "planner")
    c_start = provider.index("start", "E5", "responder")
    assert a_start < b_start < b_end < c_start < a_end
    assert provider.peak == 2
    assert max(provider.engine_running_samples) <= 1
    diagnostics = report["run_summary"]["structure_execution"]
    assert diagnostics["peak_in_flight"] == 2
    assert diagnostics["max_running_engine_operations"] == 1


def test_cp6_limit_one_prevents_overlap(tmp_path):
    plan = walkthrough_plan(max_in_flight=1, second_group=False)
    provider = ScriptedProvider(ROUTES, hold_timeout=0.3)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    provider.holds[("E3", "planner")] = lambda p: p.started("E5", "responder")
    report = engine.run()
    assert report["status"] == "success"
    assert provider.peak == 1
    assert provider.index("end", "E3", "planner") < provider.index("start", "E5", "planner")
    assert report["run_summary"]["structure_execution"]["peak_in_flight"] == 1


# Provider capacity and slot release


def _wide_run(tmp_path, provider_name, limit, holds=None, *, count=6):
    plan = wide_plan(count, max_in_flight=limit)
    provider = ScriptedProvider(hold_timeout=5.0)
    engine = make_engine(plan, tmp_path, provider, provider_for_role=lambda role: provider_name)
    engine.initialize()
    if holds is not None:
        holds(engine, provider)
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    return engine, provider, report["run_summary"]["structure_execution"]


def _hold_all_until(predicate):
    def install(engine, provider):
        for index in range(1, 7):
            provider.holds[(f"W{index}", "planner")] = lambda p, e=engine: predicate(p, e)
    return install


def test_cp7_openrouter_reaches_six(tmp_path):
    _, provider, diagnostics = _wide_run(tmp_path, "openrouter", 6, _hold_all_until(lambda p, e: p.peak >= 6))
    assert provider.peak == 6
    assert diagnostics["peak_in_flight"] == 6
    assert diagnostics["effective_provider_limits"]["openrouter"] == 6
    assert diagnostics["requested_max_in_flight_llm_calls"] == 6


def test_cp7_ollama_ceiling_four_admits_next_waiting_call_when_a_slot_opens(tmp_path):
    def holds(engine, provider):
        def rank(p, element_id):
            starts = [eid for kind, eid, _role, _n in p.events if kind == "start"]
            return starts.index(element_id) if element_id in starts else None

        def predicate_for(element_id):
            def predicate(p):
                position = rank(p, element_id)
                if position == 0:
                    return p.peak >= 4 and engine.structure_capacity.waited >= 2
                if position in (1, 2, 3):
                    return sum(1 for kind, *_ in p.events if kind == "start") >= 5
                return True
            return predicate

        for index in range(1, 7):
            provider.holds[(f"W{index}", "planner")] = predicate_for(f"W{index}")

    engine, provider, diagnostics = _wide_run(tmp_path, "ollama", 6, holds)
    assert provider.peak == 4
    assert diagnostics["effective_provider_limits"]["ollama"] == 4
    assert diagnostics["peak_in_flight_by_provider"] == {"ollama": 4}
    assert diagnostics["calls_that_waited_for_capacity"] == 2
    starts = [(kind, eid) for kind, eid, _r, _n in provider.events]
    fifth_start = [i for i, (kind, _e) in enumerate(starts) if kind == "start"][4]
    first_end = next(i for i, (kind, _e) in enumerate(starts) if kind == "end")
    assert first_end < fifth_start                                  # admitted only after a slot opened
    assert sum(1 for kind, _ in starts[:fifth_start] if kind == "end") == 1   # three still in flight


def test_cp7_ollama_configured_two_peaks_at_two(tmp_path):
    _, provider, diagnostics = _wide_run(tmp_path, "ollama", 2,
                                         _hold_all_until(lambda p, e: p.peak >= 2))
    assert provider.peak == 2 and diagnostics["peak_in_flight"] == 2
    assert diagnostics["effective_provider_limits"]["ollama"] == 2


def test_cp7_other_providers_stay_at_two(tmp_path):
    _, provider, diagnostics = _wide_run(tmp_path, "anthropic", 6,
                                         _hold_all_until(lambda p, e: p.peak >= 2))
    assert provider.peak == 2
    assert diagnostics["peak_in_flight_by_provider"] == {"anthropic": 2}


def test_cp7_failed_attempt_frees_its_slot(tmp_path):
    def holds(engine, provider):
        # W1 fails only once four calls are in flight; the others stay open
        # until a fifth call has been admitted into the slot W1's failure freed.
        provider.fail_once.add(("W1", "planner"))
        provider.holds[("W1", "planner")] = lambda p: p.peak >= 4 or p.ended("W1", "planner")
        for index in range(2, 7):
            provider.holds[(f"W{index}", "planner")] = (
                lambda p: p.ended("W1", "planner") and sum(1 for k, *_ in p.events if k == "start") >= 5)

    engine, provider, diagnostics = _wide_run(tmp_path, "ollama", 4, holds)
    assert diagnostics["released_after_error"] == 1
    assert engine.structure_capacity.in_flight == 0
    assert provider.calls()[("W1", "planner")] == 2            # failed attempt + retry
    assert diagnostics["admitted_calls"] == sum(provider.calls().values()) == 7
    assert provider.peak == 4
    first_end = next(i for i, event in enumerate(provider.events) if event[0] == "end")
    assert provider.events[first_end][1] == "W1"                    # the failed attempt
    fifth_start = [i for i, event in enumerate(provider.events) if event[0] == "start"][4]
    assert first_end < fifth_start and provider.events[fifth_start][3] == 4


def test_cp7_outside_conditional_call_uses_the_same_pool(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    provider.holds[("E3", "planner")] = lambda p: p.calls()[("E1", "planner")] >= 2
    report = engine.run()
    assert report["status"] == "success"
    e1_branch_start = [i for i, (k, eid, r, _n) in enumerate(provider.events)
                       if k == "start" and eid == "E1"][1]
    assert provider.events[e1_branch_start][3] == 2           # A still in flight: the pool is shared
    diagnostics = report["run_summary"]["structure_execution"]
    assert diagnostics["admitted_calls"] == sum(provider.calls().values())
    assert diagnostics["peak_in_flight"] == 2


def test_cp7_mixed_providers_respect_one_run_wide_limit(tmp_path):
    plan = walkthrough_plan(max_in_flight=3)
    provider = ScriptedProvider(ROUTES, delay=0.02)
    mapping = {"planner": "ollama", "responder": "openrouter", "tool": "anthropic"}
    engine = make_engine(plan, tmp_path, provider, provider_for_role=lambda role: mapping.get(role, "anthropic"))
    report = engine.run()
    assert report["status"] == "success"
    diagnostics = report["run_summary"]["structure_execution"]
    assert diagnostics["peak_in_flight"] <= 3 and provider.peak <= 3
    assert diagnostics["effective_provider_limits"] == {"anthropic": 2, "ollama": 3, "openrouter": 3}
    for name, peak in diagnostics["peak_in_flight_by_provider"].items():
        assert peak <= diagnostics["effective_provider_limits"][name]


def test_cp7_capacity_controller_limits():
    controller = ProviderCapacityController(6)
    assert controller.effective_limit("openrouter") == 6
    assert controller.effective_limit("ollama") == 4
    assert controller.effective_limit("ollama_cloud") == 4
    assert controller.effective_limit("anthropic") == 2
    assert ProviderCapacityController(1).effective_limit("ollama") == 1
    with pytest.raises(StructureConfigError):
        ProviderCapacityController(0)


# Exactly-once accounting and reply order


class _Accounting:
    """Count effects that must occur exactly once."""

    def __init__(self, monkeypatch, engine):
        from collections import Counter
        from simulation_engine.runtime.life_cycle_engine import LifeCycleRuntime
        from simulation_engine.sub_agents.generator_main import Generator

        self.consumed = Counter()
        self.deliveries = Counter()
        self.finalised: list[int] = []
        consume, landing = LifeCycleRuntime.consume_execution, Generator.content_landing
        finalise, run_tick = engine._finalize_agent_decision_point, engine._run_tick
        self.clock = (0, 0)

        def counted_consume(runtime_self, *, decision_point, **kwargs):
            self.consumed[(runtime_self.element_id, decision_point)] += 1
            return consume(runtime_self, decision_point=decision_point, **kwargs)

        def counted_landing(generator_self, payload):
            clock = self.clock
            self.deliveries[(getattr(payload, "sender_id", None), generator_self.id, clock)] += 1
            return landing(generator_self, payload)

        def counted_finalise(dp):
            self.finalised.append(dp)
            return finalise(dp)

        monkeypatch.setattr(LifeCycleRuntime, "consume_execution", counted_consume)
        monkeypatch.setattr(Generator, "content_landing", counted_landing)
        def clocked_tick(dp, tick, *args, **kwargs):
            self.clock = (dp, tick)
            return run_tick(dp, tick, *args, **kwargs)

        monkeypatch.setattr(engine, "_finalize_agent_decision_point", counted_finalise)
        monkeypatch.setattr(engine, "_run_tick", clocked_tick)


def _agent_provider():
    from test_agent_reflection_envelope_v2 import _roles

    provider = ScriptedProvider(ROUTES, delay=0.01)
    provider.agent_roles = _roles(1)
    provider.agent_ids = {"A1", "A2", "A3"}
    return provider


@pytest.mark.parametrize("mode", ["legacy", "continuation"])
def test_cp8_exactly_once_accounting_two_ticks_two_groups(tmp_path, monkeypatch, mode):
    from collections import Counter
    plan = accounting_plan(decision_points=2, ticks=2)
    provider = _agent_provider()
    clocks = [(dp, tick) for dp in (1, 2) for tick in (1, 2)]

    def run(engine):
        engine.initialize()
        accounting = _Accounting(monkeypatch, engine)
        report = engine.run()
        assert report["status"] == "success", report["run_summary"]["execution_failures"]
        return accounting, report

    if mode == "legacy":
        engine = make_engine(plan, tmp_path, provider)
        accounting, report = run(engine)
    else:
        with continuation_engine(plan, tmp_path, provider) as (engine, store):
            accounting, report = run(engine)
            ledger = ledger_counts(store)
        total_calls = sum(provider.calls().values())
        assert ledger["invocations"] == ledger["requests"] == ledger["responses"] == total_calls
        assert set(ledger["attempts_per_request"].values()) == {1}
        assert set(ledger["requests_per_invocation"].values()) == {1}
        assert ledger["stage_status"] == {"accepted": total_calls}

    # Activations: one planner call per Generator per tick (E1 twice: Outside step + S2 branch).
    for element_id in ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"):
        expected = Counter({clock: 2 if element_id == "E1" else 1 for clock in clocks})
        assert Counter(provider.coordinates[(element_id, "planner")]) == expected, element_id
    for agent_id in ("A1", "A2", "A3"):
        assert provider.calls()[(agent_id, "task_planner")] == 4
    # Lifecycle consumption: once per Agent execution, i.e. once per tick.
    assert accounting.consumed == Counter({(agent, dp): 2 for agent in ("A1", "A2", "A3") for dp in (1, 2)})
    # Deliveries: each route lands once per tick, E1 stays Outside-owned.
    assert accounting.deliveries == Counter({(sender, receiver, clock): 1
                                             for sender, receiver in (("E3", "E4"), ("E5", "E6"), ("E6", "E1"))
                                             for clock in clocks})
    pushes = Counter((e["visit_key"], e["step_id"]) for e in engine.structure_trace if e["event"] == "snapshot_push")
    assert len(pushes) == 2 * len(clocks) and set(pushes.values()) == {1}
    entered = Counter(e["section_key"] for e in engine.structure_trace if e["event"] == "section_enter")
    exited = Counter(e["section_key"] for e in engine.structure_trace if e["event"] == "section_exit")
    assert entered == exited and len(exited) == 2 * len(clocks) and set(exited.values()) == {1}
    visits = Counter(e["visit_key"] for e in engine.structure_trace if e["event"] == "structure_enter")
    assert len(visits) == 4 * len(clocks) and set(visits.values()) == {1}
    assert accounting.finalised == [1, 2]
    for sid, count in (("S1", 4), ("S2", 4), ("S3", 4), ("S4", 4)):
        assert engine.structures[sid].state["visits_completed"] == count


def test_cp8_reversed_reply_order_maps_results_to_their_occurrences(tmp_path, monkeypatch):
    from collections import Counter
    from simulation_engine.sub_agents.generator_main import Generator

    plan = wide_plan(4, max_in_flight=4, outside_receiver="O1")
    provider = ScriptedProvider({f"W{index}": "O1" for index in range(1, 5)})
    for role in ("planner", "tool"):          # W4 answers first, W1 last
        for index in range(1, 4):
            provider.holds[(f"W{index}", role)] = (
                lambda following, r: (lambda p: p.ended(following, r)))(f"W{index + 1}", role)
    landings = Counter()
    landing = Generator.content_landing
    monkeypatch.setattr(Generator, "content_landing", lambda self, payload: (
        landings.update([(self.id, payload.sender_id, tuple(payload.content))]), landing(self, payload))[1])

    with continuation_engine(plan, tmp_path, provider, provider_for_role=lambda role: "openrouter") as (engine, store):
        report = engine.run()
        rows = [tuple(row) for row in store._conn.execute(
            "SELECT i.scope, s.accepted_return FROM invocations i JOIN stages s USING(invocation_id)")]
    assert report["status"] == "success"
    for role in ("planner", "tool"):
        ends = [eid for kind, eid, r, _ in provider.events if kind == "end" and r == role]
        assert ends == ["W4", "W3", "W2", "W1"], role
    assert landings == Counter({("O1", f"W{index}", (f"Notice from W{index}",)): 1 for index in range(1, 5)})
    section = report["decision_points"][1]["ticks"][1]["steps"]["wide"]
    for index in range(1, 5):
        results = section["structures"][f"P{index}"]["local_steps"]["cycle"]["element_results"]
        assert list(results) == [f"W{index}"]
        assert results[f"W{index}"]["results"][0]["payload"]["sender_id"] == f"W{index}"
    for scope_text, accepted in rows:      # every journaled reply belongs to its own visit
        scope = json.loads(scope_text)
        element = scope["element_id_encoded"]
        assert scope["ancestry"][0] == f"visit:dp1/t1/wide@1#1/P{element[1:]}"
        if scope["role"] == "planner":
            assert f"Nothing to do for {element}" in accepted or "Notify O1" in accepted
        if scope["role"] == "tool":
            assert f"Notice from {element}" in accepted


def test_cp7_continuation_failed_attempt_frees_its_slot_and_queued_calls_reserve_nothing(tmp_path):
    """Ledger path: attempts are reserved only once admitted to a slot."""
    from simulation_engine.continuation.provider import TransportRetryPolicy

    plan = wide_plan(6, max_in_flight=6)
    provider = ScriptedProvider(hold_timeout=5.0)
    reserved_while_queued = []
    provider.fail_once.add(("W1", "planner"))
    provider.holds[("W1", "planner")] = lambda p: p.peak >= 4 or p.ended("W1", "planner")
    for index in range(2, 7):
        provider.holds[(f"W{index}", "planner")] = (
            lambda p: p.ended("W1", "planner") and sum(1 for k, *_ in p.events if k == "start") >= 5)

    with continuation_engine(plan, tmp_path, provider, provider_for_role=lambda role: "ollama") as (engine, store):
        engine.continuation.ledger.policy = TransportRetryPolicy(
            max_attempts=3, delays_seconds=(0,), jitter_seconds=0)
        reserve = store.reserve_transport_attempt

        def observed_reserve(*args, **kwargs):
            with provider.cond:
                if provider.in_flight >= 4:
                    reserved_while_queued.append(provider.in_flight)
            return reserve(*args, **kwargs)

        store.reserve_transport_attempt = observed_reserve
        report = engine.run()
        ledger = ledger_counts(store)
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    diagnostics = report["run_summary"]["structure_execution"]
    assert provider.peak == 4 and diagnostics["peak_in_flight"] == 4
    assert diagnostics["released_after_error"] == 1
    assert engine.structure_capacity.in_flight == 0
    assert provider.calls()[("W1", "planner")] == 2
    assert sorted(ledger["attempts_per_request"].values()) == [1, 1, 1, 1, 1, 2]
    assert reserved_while_queued == []          # no attempt is reserved while four calls hold the pool
