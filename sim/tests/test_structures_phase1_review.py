"""Regression tests for parallel structure execution.

Only the provider boundary is scripted. Runs use disposable directories.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import (  # noqa: E402
    CountingEncoder,
    ScriptedProvider,
    continuation_engine,
    generator,
    ledger_counts,
    make_engine,
    route,
    scripted_agent_descriptor,
    walkthrough_plan,
    wide_plan,
)
from simulation_engine.runtime.structures import StructureSectionFailure  # noqa: E402
from test_structures_phase1 import ROUTES, _record_outer_steps  # noqa: E402
from test_structures_phase1_continue import _continuable, headless_run  # noqa: E402


def _trace(engine, name, **fields):
    return [event for event in engine.structure_trace
            if event["event"] == name and all(event.get(k) == v for k, v in fields.items())]


# Section completion after a failed or skipped action


def _r1_plan():
    plan = walkthrough_plan(max_in_flight=2)
    plan["structures"]["S1"]["execution_plan"][1]["element_ids"].append("E4")
    plan["structures"]["S1"]["execution_plan"].append(
        {"step_id": "s1_after", "type": "abm_push", "element_ids": ["E4"]})
    return plan


def test_r1_failed_native_action_keeps_the_section_open(tmp_path, monkeypatch):
    from simulation_engine.sub_agents.generator_main import Generator

    dock_and_send = Generator.dock_and_send

    def failing(self, *args, **kwargs):
        if self.id == "E3":
            raise RuntimeError("native E3 failure")
        return dock_and_send(self, *args, **kwargs)

    monkeypatch.setattr(Generator, "dock_and_send", failing)
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(_r1_plan(), tmp_path, provider)
    engine.initialize()
    _record_outer_steps(engine)
    finalised = []
    monkeypatch.setattr(engine, "_finalize_agent_decision_point", lambda dp: finalised.append(dp) or {})
    with pytest.raises(StructureSectionFailure, match="native E3 failure"):
        engine.run()
    assert _trace(engine, "local_step_failed", structure_id="S1", local_step_id="s1_cycle")
    assert not _trace(engine, "local_step_start", structure_id="S1", local_step_id="s1_after")
    assert not _trace(engine, "structure_exit", structure_id="S1")
    assert not _trace(engine, "section_exit")
    outer = [event["step_id"] for event in _trace(engine, "outer_step_start")]
    assert outer == ["outside_e1", "outside_e2", "parallel_structures"]     # no Outside setup
    assert not _trace(engine, "section_enter", step_id="second_group")
    assert provider.calls()[("E4", "planner")] == 0
    assert not _trace(engine, "element_action", element_id=repr("E4"))
    assert finalised == []
    assert engine.structures["S1"].state["status"] == "failed"
    persisted = json.loads(next(Path(tmp_path).rglob("run_report.json")).read_text())
    assert persisted["status"] == "error"


def test_r1_inactive_element_skip_still_completes_the_section(tmp_path):
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(_r1_plan(), tmp_path, provider)
    engine.initialize()
    engine.elements["E3"].element_active = False
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    s1 = report["decision_points"][1]["ticks"][1]["steps"]["parallel_structures"]["structures"]["S1"]
    assert s1["status"] == "finished"
    assert s1["local_steps"]["s1_cycle"]["element_results"]["E3"]["error"] == "element_inactive"
    assert provider.calls()[("E4", "planner")] == 1
    assert "s1_after" in s1["local_steps"]
    assert _trace(engine, "section_enter", step_id="second_group")


def test_flat_multi_target_cycle_preserves_failure_aggregation(tmp_path, monkeypatch):
    from simulation_engine.sub_agents.generator_main import Generator

    plan = wide_plan(2, max_in_flight=1)
    plan.pop("structures")
    plan["run_config"]["execution_plan"] = [
        {"step_id": "flat", "type": "element_cycle", "element_ids": ["W1", "W2"]}]
    provider = ScriptedProvider()
    engine = make_engine(plan, tmp_path, provider)
    native = Generator.dock_and_send

    def fail_first(self, **kwargs):
        if self.id == "W1":
            raise RuntimeError("flat W1 failure")
        return native(self, **kwargs)

    monkeypatch.setattr(Generator, "dock_and_send", fail_first)
    report = engine.run()
    step = report["decision_points"][1]["ticks"][1]["steps"]["flat"]
    assert [row["element_id"] for row in step["failures"]] == ["W1"]
    assert provider.calls() == {("W2", "planner"): 1}


# Delivery to inactive peers


def test_r7_inactive_peer_member_rejects_dynamic_delivery(tmp_path):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    plan["structures"]["S2"]["initial_active"] = False
    provider = ScriptedProvider({**ROUTES, "E3": "E5"})
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    engine.network_obj.network_object_landing(route("E3", "E5"))      # runtime route into inactive S2
    engine.network_obj.update_network_snapshot()
    e5 = engine.elements["E5"]
    memory_before = json.dumps(e5.json_task.get("memory"), default=str)
    report = engine.run()
    section = report["decision_points"][1]["ticks"][1]["steps"]["parallel_structures"]
    assert section["participants"] == ["S1"]                            # S2 stays unscheduled
    assert section["structures"]["S2"]["status"] == "inactive"
    blob = json.dumps(section["structures"]["S1"]["local_steps"]["s1_cycle"], default=str)
    assert "peer_delivery_prohibited" in blob
    assert e5._inbound_sequence == 0
    assert json.dumps(e5.json_task.get("memory"), default=str) == memory_before
    assert provider.calls()[("E5", "planner")] == 0


# Unsupported action validation


@pytest.mark.parametrize("location", ["outer", "local", "local_conditional"])
def test_r8_unsupported_action_is_rejected_before_execution_everywhere(tmp_path, location):
    from simulation_engine.continuation.provider import UnsupportedRestoreContractError

    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    action = "update_element_active_to_json_task"
    if location == "outer":
        plan["run_config"]["execution_plan"][0]["action"] = action
    elif location == "local":
        plan["structures"]["S1"]["execution_plan"][1]["action"] = action
    else:
        plan["structures"]["S1"]["conditional_execution"]["flows"][0]["stages"][1]["action"] = action
    provider = ScriptedProvider(ROUTES)
    with continuation_engine(plan, tmp_path, provider) as (engine, _store):
        with pytest.raises(UnsupportedRestoreContractError, match="dock_and_send|conditional"):
            engine.run()
    assert provider.calls() == {}
    assert not getattr(engine, "structure_trace", [])


# Termination during provider calls


# The runner records an external interrupt as ``cancelled`` on the continuation
# path and as ``failed`` on the legacy path (pre-existing runner behaviour).
@pytest.mark.parametrize("continuation, status", [(True, "cancelled"), (False, "failed")],
                         ids=["ledger", "legacy_gate"])
def test_r2_sigterm_while_a_lane_awaits_its_provider_unwinds_every_lane(tmp_path, continuation, status):
    plan = walkthrough_plan(max_in_flight=2, second_group=False)
    if continuation:
        plan = _continuable(plan)
    run = headless_run(tmp_path, plan, "sigterm", expect=status, exit_timeout=45)
    kinds = [event["kind"] for event in run["events"]]
    assert kinds.index("sigterm") < kinds.index("released") < kinds.index("worker_returned")
    assert any(event["kind"] == "returned" and (event["element"], event["role"]) == ("E3", "planner")
               for event in run["events"])                              # the held call was released
    returned = next(event for event in run["events"] if event["kind"] == "worker_returned")
    assert returned["lanes_alive"] == []                                # every turn waiter unwound
    assert "interrupted" in str(run["state"].error) or status == "cancelled"


# Transport timeout and capacity


def test_r3_timed_out_transport_keeps_its_slot_until_it_returns(tmp_path, monkeypatch):
    from dataclasses import replace

    from simulation_engine.continuation import ledger as ledger_module
    from simulation_engine.continuation.provider import TransportRetryPolicy

    prepared = ledger_module.request_as_prepared
    monkeypatch.setattr(ledger_module, "request_as_prepared",
                        lambda request: replace(prepared(request), timeout=1))
    # W1's first transport outlives its 1 s deadline by 1.5 s; its retry (or
    # W2, queued behind the single slot) must not be sent alongside it.
    provider = ScriptedProvider(hold_timeout=2.5)
    provider.holds[("W1", "planner")] = lambda p: p.calls()[("W1", "planner")] >= 2
    with continuation_engine(wide_plan(2, max_in_flight=1), tmp_path, provider) as (engine, store):
        engine.continuation.ledger.policy = TransportRetryPolicy(delays_seconds=(0.2,), jitter_seconds=0.0)
        report = engine.run()
        counts = ledger_counts(store)
    assert report["status"] == "success"
    assert provider.peak == 1                       # live transports, measured at the boundary
    capacity = engine.structure_execution_diagnostics()
    assert capacity["peak_in_flight"] == 1
    assert capacity["released_after_error"] == 1
    assert sorted(counts["attempts_per_request"].values()) == [1, 2]
    order = [(kind, element) for kind, element, role, _ in provider.events if role == "planner"]
    assert order.index(("end", "W1")) < order.index(("start", "W2"))  # W2 waited for the zombie


# Pausing and cancellation at admission


def test_r4_call_queued_behind_capacity_is_not_sent_after_pause(tmp_path):
    run = headless_run(tmp_path, _continuable(wide_plan(2, max_in_flight=1)), "pause_queued")
    paused, resumed = run["pids"]
    dispatches = lambda pid: Counter((event["element"], event["role"]) for event in run["events"]
                                     if event["kind"] == "dispatch" and event["pid"] == pid)
    by_element = lambda ledger: {(next(e for e in ("W1", "W2") if e in str(r["element"])), r["role"]): r
                                 for r in ledger["requests"]}
    assert dispatches(paused) == Counter({("W1", "planner"): 1})        # W2 never sent while paused
    assert run["final"]["capacity"]["admitted_calls"] == 2
    at_pause = by_element(run["stopped"]["ledger"])
    assert at_pause[("W2", "planner")]["attempts"] == 0                 # journaled, never reserved
    assert dispatches(resumed) == Counter({("W2", "planner"): 1})       # sent once after resume
    final = by_element(run["ledger"])
    assert final[("W2", "planner")]["attempts"] == final[("W2", "planner")]["responses"] == 1
    assert final[("W1", "planner")]["attempts"] == 1


def test_r4_section_cancellation_at_admission_wins_over_a_freed_slot():
    from simulation_engine.runtime.structures import ProviderCapacityController, _SectionAbort

    capacity = ProviderCapacityController(1)
    first = capacity.slot("openrouter")
    first.__enter__()
    cancelled = threading.Event()
    outcome: list[str] = []

    def queued() -> None:
        try:
            with capacity.slot("openrouter", abort=cancelled.is_set):
                outcome.append("admitted")
        except _SectionAbort:
            outcome.append("aborted")

    thread = threading.Thread(target=queued)
    thread.start()
    deadline = time.monotonic() + 5
    while capacity.waited < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    with capacity._cv:                  # the section is cancelled as the slot frees
        cancelled.set()
        first.__exit__(None, None, None)
    thread.join(5)
    assert outcome == ["aborted"]
    assert capacity.admitted == 1


# Shared fixtures for embeddings and publication


PATHWAYS = [{"kind": "edge", "source_var": "mobility", "target_var": "choice",
             "reasoning": f"Mechanism {index}"} for index in range(3)]
QUERY = {"query_id": "Q1", "domains": ["mobility"], "question": "How does mobility shape this choice?"}


def _agent_section_plan(*, reflection: bool = False, max_in_flight: int = 2, sibling: bool = False,
                        agents=(("A1", "household"), ("A2", "firm"))):
    """One section: P1 = {A1 (household)}, P2 = {A2 (firm)}; identical pathways.

    With ``sibling`` another peer PW = {W} runs one Generator planner call.
    """
    elements, structures = [], {}
    for index, (agent_id, agent_type) in enumerate(agents, start=1):
        descriptor = scripted_agent_descriptor(agent_id, agent_type)
        descriptor["pathways"] = json.loads(json.dumps(PATHWAYS))
        elements.append(descriptor)
        structures[f"P{index}"] = {"element_ids": [agent_id], "execution_plan": [
            {"step_id": "cycle", "type": "element_cycle", "element_ids": [agent_id], "action": "dock_and_send"}]}
    if sibling:
        elements.append(generator("W"))
        structures["PW"] = {"element_ids": ["W"], "execution_plan": [
            {"step_id": "cycle", "type": "element_cycle", "element_ids": ["W"], "action": "dock_and_send"}]}
    ids = [element["id"] for element in elements]
    return {
        "elements": elements, "abm": {"access_level": {element_id: "none" for element_id in ids}},
        "network": {}, "lifecycle": {"rules": []}, "structures": structures,
        "run_config": {"run_id": "structures-agents", "seed": 5, "decision_points": 1,
                       "ticks_per_decision_point": 1,
                       "execution_plan": [{"step_id": "agents", "type": "structure_section",
                                           "structure_ids": list(structures)}],
                       "reflection_ingestion": {"enabled": reflection},
                       "structure_execution": {"max_in_flight_llm_calls": max_in_flight}},
    }


def _retrieval_provider(agent_ids=("A1", "A2")):
    from test_agent_reflection_envelope_v2 import _roles

    provider = ScriptedProvider({}, delay=0.02)
    provider.agent_roles = _roles(1)
    provider.agent_roles["decomposition"] = lambda _payload: {"decomposition": {
        "profile_fields": [{"domain": "mobility", "role": "direct_candidate"}], "queries": [dict(QUERY)]}}
    provider.agent_ids = set(agent_ids)
    return provider


def _install_encoder(engine, encoder) -> None:
    for agent_id in ("A1", "A2"):
        engine.elements[agent_id].pathway_retrieval_registry.encoder_factory = lambda _settings: encoder


# Shared pending embedding dispatch


def test_r5_two_agents_share_one_pending_embedding_dispatch(tmp_path):
    provider = _retrieval_provider()
    encoder = CountingEncoder()
    with continuation_engine(_agent_section_plan(), tmp_path, provider) as (engine, store):
        engine.initialize()
        _install_encoder(engine, encoder)
        report = engine.run()
        embedding_rows = [tuple(row) for row in store._conn.execute(
            "SELECT r.request_id, (SELECT COUNT(*) FROM transport_attempts a WHERE a.request_id = r.request_id) "
            "FROM requests r JOIN invocations i USING(invocation_id) "
            "WHERE json_extract(i.scope, '$.role') = 'embedding'").fetchall()]
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    # Pathway index (3 texts) and query (1 text) are identical for A1 and A2.
    assert sorted(len(texts) for texts in encoder.calls) == [1, 3]
    assert len(embedding_rows) == 2 and all(attempts == 1 for _rid, attempts in embedding_rows)
    for agent_id in ("A1", "A2"):
        registry = engine.elements[agent_id].pathway_retrieval_registry
        assert registry.index_count == 1                                # each lane got the vectors
    waits = [event for event in engine.structure_trace if event["event"] == "element_action"]
    assert {event["element_owner"] for event in waits} >= {"P1", "P2"}


# Legacy embedding capacity


def test_r6_legacy_remote_embedding_waits_for_capacity_and_yields_the_turn(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from simulation_engine.runtime.structures import ProviderCapacityController
    from simulation_engine.sub_agents import pathway_retrieval

    plan = _agent_section_plan(agents=(("A1", "household"),), sibling=True)
    provider = _retrieval_provider(agent_ids=("A1",))
    # Generator planner (W) and the remote embedding share OpenRouter; the
    # Agent's chat roles use another provider so only the embedding queues.
    engine = make_engine(plan, tmp_path, provider,
                         provider_for_role=lambda role: "openrouter" if role == "planner" else "anthropic")
    engine.initialize()
    engine.structure_capacity = ProviderCapacityController(2, provider_ceilings={"openrouter": 1})
    registry = engine.elements["A1"].pathway_retrieval_registry
    registry.openrouter_config_provider = lambda: {"apikey": "offline-fixture"}
    posts: list[dict] = []

    class Response:
        def __init__(self, count):
            self.count = count

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(self.count)]}

    def post(url, headers=None, json=None, timeout=None):     # the transport boundary
        posts.append({"inputs": len(json["input"]),
                      "sibling_open": provider.started("W", "planner") and not provider.ended("W", "planner")})
        return Response(len(json["input"]))

    monkeypatch.setattr(pathway_retrieval, "requests", SimpleNamespace(post=post))
    seen: dict = {}

    def hold_sibling(_provider):
        # W keeps the only OpenRouter slot until the embedding queues for it.
        if engine.structure_capacity.waited >= 1 and "statuses" not in seen:
            scheduler = engine._active_section_scheduler
            seen["statuses"] = {ctx.structure_id: ctx.status for ctx in scheduler.contexts}
            seen["holder"] = scheduler._holder
            seen["posts"] = len(posts)
        return "statuses" in seen

    provider.hold_timeout = 3.0
    provider.holds[("W", "planner")] = hold_sibling
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    assert sorted(post["inputs"] for post in posts) == [1, 3]           # index + query
    assert not any(post["sibling_open"] for post in posts)              # never alongside W
    assert seen["posts"] == 0                                           # queued, not sent
    assert seen["statuses"]["P1"] == "waiting_llm" and seen["holder"] is None   # turn yielded
    capacity = engine.structure_capacity.diagnostics()
    assert capacity["peak_in_flight_by_provider"]["openrouter"] == 1


# Published Reflection row order

PUBLISHED_TABLES = ("agent_placement_table", "grid_state_table", "harness_trace_table",
                    "simulation_tool_call_table", "docking_protocol_table")


def _reflection_run(root, *, reverse: bool):
    provider = _retrieval_provider()
    provider.agent_roles["decomposition"] = lambda _payload: {"decomposition": {
        "profile_fields": [{"domain": "mobility", "role": "direct_candidate"}], "queries": []}}
    # One Agent's first reply is held until the other Agent has finished.
    first, last = ("A2", "A1") if reverse else ("A1", "A2")
    provider.holds[(last, "task_planner")] = lambda p: p.ended(first, "tool_planner")
    engine = make_engine(_agent_section_plan(reflection=True), root, provider)
    engine.initialize()
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    exits = [event["structure_id"] for event in engine.structure_trace if event["event"] == "structure_exit"]
    return engine.reflection_collector.build_capture_payload(), exits, provider


def _published(capture):
    """What Reflection reads: the candidate payload, context tables, envelope order."""
    candidate = capture["candidate_reflection_payload"]
    tables = {table: candidate["simulation_context"][table] for table in PUBLISHED_TABLES}
    return {"candidate_tables": tables, "candidate_agents": candidate["agents"],
            "context_tables": {table: capture["context_tables"][table] for table in PUBLISHED_TABLES},
            "envelope_agents": [envelope["agent"]["agent_id"] for envelope in capture["accepted_envelopes"]]}


def test_r9_reply_timing_does_not_reorder_published_reflection_rows(tmp_path):
    natural, natural_exits, _ = _reflection_run(tmp_path / "natural", reverse=False)
    reversed_, reversed_exits, provider = _reflection_run(tmp_path / "reversed", reverse=True)
    assert natural_exits == ["P1", "P2"] and reversed_exits == ["P2", "P1"]   # timing really reversed
    # (independent replies resume promptly: P2 finished while P1 still waited)
    assert provider.index("end", "A2", "tool_planner") < provider.index("end", "A1", "task_planner")
    expected, observed = _published(natural), _published(reversed_)
    assert expected["envelope_agents"] == ["A1", "A2"]                      # execution-occurrence order
    placements = [row["agent_id"] for row in expected["candidate_tables"]["agent_placement_table"]]
    assert placements and placements == sorted(placements, key=["A1", "A2"].index)
    for part in ("candidate_tables", "context_tables"):
        for table in PUBLISHED_TABLES:
            assert observed[part][table] == expected[part][table], (part, table)
    assert observed["candidate_agents"] == expected["candidate_agents"]
    assert observed["envelope_agents"] == expected["envelope_agents"]


# Section diagnostics after continuation


def _six_wide_then_serial():
    plan = _continuable(wide_plan(6, max_in_flight=6))
    plan["elements"].append(generator("O1"))
    plan["abm"]["access_level"]["O1"] = "none"
    plan["run_config"]["execution_plan"].append(
        {"step_id": "serial_after", "type": "element_cycle", "element_ids": ["O1"], "action": "dock_and_send"})
    return plan


def test_r10_continue_keeps_completed_section_diagnostics(tmp_path):
    baseline = headless_run(tmp_path / "baseline", _six_wide_then_serial(), "six_then_serial")
    resumed = headless_run(tmp_path / "resumed", _six_wide_then_serial(), "after_section")
    killed, continued = resumed["pids"]
    kill = next(event for event in resumed["events"] if event["kind"] == "kill")
    assert kill["reason"] == "serial_step_after_section"
    assert not [e for e in resumed["events"] if e["kind"] == "dispatch" and e["pid"] == continued
                and e["element"] != "O1"]                                # the section was not re-run
    expected = baseline["report"]["run_summary"]
    observed = resumed["report"]["run_summary"]
    capacity = observed["structure_execution"]
    assert [section["section_key"] for section in capacity["sections"]] == ["dp1/t1/wide@1#1"]
    assert capacity["sections"][0]["completion_order"] == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert capacity["peak_in_flight"] == capacity["peak_in_flight_by_provider"]["openrouter"] == 6
    assert capacity["admitted_calls"] == expected["structure_execution"]["admitted_calls"] == 7
    # The full run_summary; only the Reflection raw path names each attempt's own directory.
    for summary in (expected, observed):
        summary["reflection_ingestion"].pop("raw_path")
    assert observed == expected


@pytest.mark.parametrize("continuation,status", [(True, "cancelled"), (False, "failed")])
def test_provider_returns_after_interrupt_grace(tmp_path, continuation, status):
    plan = walkthrough_plan(second_group=False)
    run = headless_run(tmp_path, _continuable(plan) if continuation else plan, "sigterm_late", expect=status)
    events = run["events"]
    kinds = [e["kind"] for e in events]
    assert kinds.index("worker_returned") < kinds.index("released")
    assert next(e["lanes_alive"] for e in events if e["kind"] == "worker_returned") == []
    assert "closed_store_access" not in kinds and "late_effect" not in kinds
    assert events[-1] == {"kind": "late_lanes", "lanes": [], "pid": run["pids"][0]}
    signal_time = next(e["when"] for e in events if e["kind"] == "sigterm")
    scheduler_return = next(e["when"] for e in events if e["kind"] == "scheduler_return")
    assert scheduler_return - signal_time < 0.45


def test_retry_expires_while_previous_transport_still_occupies_capacity(tmp_path, monkeypatch):
    from dataclasses import replace
    from structures_phase1_fixture import ScriptedTransport
    from simulation_engine.continuation.provider import ProviderSuspension, TransportRetryPolicy

    prepare = ScriptedTransport.prepare
    monkeypatch.setattr(ScriptedTransport, "prepare",
                        lambda self, *args, **kwargs: replace(prepare(self, *args, **kwargs), timeout=1))
    release = threading.Event()
    provider = ScriptedProvider(hold_timeout=5)
    provider.holds[("W1", "planner")] = lambda _: release.is_set()
    with continuation_engine(wide_plan(1, max_in_flight=1), tmp_path, provider) as (engine, store):
        engine.continuation.ledger.policy = TransportRetryPolicy(
            max_attempts=2, allowance_deadline_seconds=1, delays_seconds=(0.1,), jitter_seconds=0)
        try:
            with pytest.raises(ProviderSuspension) as err:
                engine.run()
            assert err.value.detail["reason"] == "allowance_exhausted"
            from simulation_engine.continuation.store import parse_utc
            deadline = store.budget("transport::" + err.value.detail["invocation_id"])["allowance_deadline_at"]
            assert 0 <= time.time() - parse_utc(deadline).timestamp() < 0.5
            assert provider.in_flight == engine.structure_capacity.in_flight == 1
            assert provider.peak == engine.structure_capacity.peak_in_flight == 1
            assert provider.calls() == {("W1", "planner"): 1}
            assert list(ledger_counts(store)["attempts_per_request"].values()) == [1]
        finally:
            release.set()
        with engine.structure_capacity.slot("openrouter"):
            assert provider.in_flight == 0


def test_disabled_reflection_releases_results_while_peer_holds_join(tmp_path, monkeypatch):
    import gc
    import weakref
    from simulation_engine.sub_agents.generator_main import Generator

    class Payload(str):
        pass

    refs = []
    samples = []
    native = Generator.dock_and_send

    def action(self, **kwargs):
        if self.id == "W2":
            return native(self, **kwargs)
        blob = Payload("x" * 1_000_000)
        refs.append(weakref.ref(blob))
        return {"ok": True, "payload": blob}

    monkeypatch.setattr(Generator, "dock_and_send", action)
    plan = wide_plan(2, max_in_flight=2)
    plan["structures"]["P1"]["execution_plan"] = [
        {"type": "element_cycle", "element_ids": ["W1"], "step_id": str(i)} for i in range(5)]
    plan["run_config"]["execution_plan"][0]["structure_ids"] = ["P2", "P1"]
    provider = ScriptedProvider()
    engine = make_engine(plan, tmp_path, provider)
    engine.initialize()
    engine.report_config["include_docking_results"] = False
    assert not engine.reflection_collector.enabled

    def observe(_):
        lane = engine._active_section_scheduler._by_id["P1"]
        if lane.status != "finished":
            return False
        assert len(refs) == 5
        gc.collect()
        samples.append((sum(ref() is not None for ref in refs), len(lane.deferred_effects), len(lane.deferred_tokens)))
        return True

    provider.holds[("W2", "planner")] = observe
    assert engine.run()["status"] == "success"
    assert samples == [(0, 0, 0)]


def test_enabled_reflection_replay_matches_complete_envelopes_and_context(tmp_path):
    captures = []
    for scenario in ("reflection_uninterrupted", "reflection_before_join"):
        root = tmp_path / scenario
        headless_run(root, _continuable(_agent_section_plan(reflection=True)), scenario)
        paths = list(root.rglob("reflection_signals_capture.json"))
        capture = next(c for p in paths if len((c := json.loads(p.read_text()))["accepted_envelopes"]) == 2)
        assert [e["agent"]["agent_id"] for e in capture["accepted_envelopes"]] == ["A1", "A2"]
        captures.append([capture[k] for k in ("accepted_envelopes", "context_tables", "candidate_reflection_payload")])
    assert captures[0] == captures[1]
