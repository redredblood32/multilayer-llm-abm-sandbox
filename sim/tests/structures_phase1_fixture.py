"""Offline fixture for the parallel structure tests.

Real Generator elements and the production processor run unchanged; only the
provider boundary is scripted. The scripted provider records every call's
start and end, the number of calls in flight, and can hold individual calls
open until a condition holds, so tests can force overlapping replies.
"""
from __future__ import annotations

import copy
import contextlib
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from simulation_engine.llm.prepared_transport import DispatchResult, StaticPreparedTransport
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
from simulation_engine.runtime.structures import current_element_id

GENERATOR_ROLES = tuple(runtime.SIM_ENGINE_GENERATOR_LLM_ROLES)
AGENT_ROLES = tuple(runtime.SIM_ENGINE_AGENT_LLM_ROLES)


def generator(element_id: Any) -> dict[str, Any]:
    return {"id": element_id, "type": "generator", "abm_snapshot_access": "none"}


def agent_descriptor(element_id: Any, agent_type: str) -> dict[str, Any]:
    return {"id": element_id, "type": "agent", "agent_type": agent_type,
            "profile": {"mobility": "limited"}, "memory_summarize": False,
            "memory_token_limit": 100000}


def scripted_agent_descriptor(element_id: Any, agent_type: str) -> dict[str, Any]:
    """Agent with a minimal authored prompt design (one decision item)."""
    descriptor = agent_descriptor(element_id, agent_type)
    descriptor["agent_prompt_design"] = {
        "schema_version": "simulation_agent_prompt_design.v3",
        "task_planner_instructions": "Select every authored item.",
        "responder_instructions": "Answer each selected item.",
        "authored_task": "Make the declared decisions.",
        "authored_items": [{"item_id": "A1", "kind": "question", "text": "Make decision 1.",
                            "authored_subitem_ordinal": 1,
                            "outcome_contract": {"mode": "catalogue", "options": [
                                {"key": "YES", "label": "Yes"}, {"key": "NO", "label": "No"}]}}],
    }
    return descriptor


def route(source: Any, *targets: Any) -> dict[str, Any]:
    return {"layer_id": 1, "task_type": "ADD", "element_id": source, "element_type": "Generator",
            "element_connections": [{"element_id": target, "element_type": "Generator",
                                     "narrative": f"{source}->{target}"} for target in targets]}


def walkthrough_plan(*, run_id: str = "structures-walkthrough", decision_points: int = 1,
                     ticks: int = 1, max_in_flight: int | None = None,
                     second_group: bool = True) -> dict[str, Any]:
    """E1 -> E2 -> [S1 || S2] -> Outside setup -> [S3 || S4].

    S1 = {E3, E4}: snapshot push to E3, E3 cycle, flow E3 -> E4.
    S2 = {E5, E6}: E5 cycle, snapshot push to E6, flow E5 -> E6 -> Outside E1.
    S3 = {E7}, S4 = {E8}: one cycle each (second parallel group).
    """
    ids = ["E1", "E2", "E3", "E4", "E5", "E6"] + (["E7", "E8"] if second_group else [])
    structures: dict[str, Any] = {
        "S1": {
            "name": "S1", "initial_active": True, "element_ids": ["E3", "E4"],
            "execution_plan": [
                {"step_id": "s1_snapshot", "type": "abm_push", "element_ids": ["E3"]},
                {"step_id": "s1_cycle", "type": "element_cycle", "element_ids": ["E3"],
                 "action": "dock_and_send"},
            ],
            "conditional_execution": {"flows": [{"flow_id": "E3_to_E4", "stages": [
                {"generator_id": "E3", "action": "dock_and_send"},
                {"generator_id": "E4", "action": "dock_and_send"}]}]},
        },
        "S2": {
            "name": "S2", "initial_active": True, "element_ids": ["E5", "E6"],
            "execution_plan": [
                {"step_id": "s2_cycle", "type": "element_cycle", "element_ids": ["E5"],
                 "action": "dock_and_send"},
                {"step_id": "s2_snapshot", "type": "abm_push", "element_ids": ["E6"]},
            ],
            "conditional_execution": {"flows": [{"flow_id": "E5_to_E6_to_E1", "stages": [
                {"generator_id": "E5", "action": "dock_and_send"},
                {"generator_id": "E6", "action": "dock_and_send"},
                {"generator_id": "E1", "action": "dock_and_send"}]}]},
        },
    }
    outer = [
        {"step_id": "outside_e1", "type": "element_cycle", "element_ids": ["E1"], "action": "dock_and_send"},
        {"step_id": "outside_e2", "type": "element_cycle", "element_ids": ["E2"], "action": "dock_and_send"},
        {"step_id": "parallel_structures", "type": "structure_section", "structure_ids": ["S1", "S2"]},
        {"step_id": "outside_setup", "type": "network_snapshot"},
    ]
    if second_group:
        structures["S3"] = {"element_ids": ["E7"], "execution_plan": [
            {"step_id": "s3_cycle", "type": "element_cycle", "element_ids": ["E7"], "action": "dock_and_send"}]}
        structures["S4"] = {"element_ids": ["E8"], "execution_plan": [
            {"step_id": "s4_cycle", "type": "element_cycle", "element_ids": ["E8"], "action": "dock_and_send"}]}
        outer.append({"step_id": "second_group", "type": "structure_section", "structure_ids": ["S3", "S4"]})
    run_config: dict[str, Any] = {
        "run_id": run_id, "seed": 11, "decision_points": decision_points,
        "ticks_per_decision_point": ticks, "execution_plan": outer,
        "conditional_execution": {"flows": []},
        "reflection_ingestion": {"enabled": False},
    }
    if max_in_flight is not None:
        run_config["structure_execution"] = {
            "engine_updates": "sequential", "llm_calls": "parallel_across_structures",
            "max_in_flight_llm_calls": max_in_flight, "reply_order": "ready_with_dependencies",
            "barrier": "structure_section",
        }
    return {
        "elements": [generator(element_id) for element_id in ids],
        "abm": {"access_level": {element_id: "none" for element_id in ids}},
        "network": {"signaling_payload_batch": [route("E3", "E4"), route("E5", "E6"), route("E6", "E1")]},
        "lifecycle": {"rules": []},
        "structures": structures,
        "run_config": run_config,
    }


def accounting_plan(*, run_id: str = "structures-accounting", decision_points: int = 1,
                    ticks: int = 2, max_in_flight: int = 2, budget: int = 10) -> dict[str, Any]:
    """Walkthrough plus one lifecycle-managed Agent in S1, S2 and S3.

    A1 (household) in S1 and A2 (firm) in S2 are peers with distinct types;
    A3 reuses ``household`` in the later group, which is allowed.
    """
    plan = walkthrough_plan(run_id=run_id, decision_points=decision_points, ticks=ticks,
                            max_in_flight=max_in_flight)
    placements = {"S1": ("A1", "household"), "S2": ("A2", "firm"), "S3": ("A3", "household")}
    for sid, (agent_id, agent_type) in placements.items():
        plan["elements"].append(scripted_agent_descriptor(agent_id, agent_type))
        plan["abm"]["access_level"][agent_id] = "none"
        structure = plan["structures"][sid]
        structure["element_ids"].append(agent_id)
        structure["execution_plan"].append({"step_id": f"{sid.lower()}_agent", "type": "element_cycle",
                                            "element_ids": [agent_id], "action": "dock_and_send"})
    plan["lifecycle"] = {"rules": [{"rule_id": "always", "agent_type": "*", "budget": budget}]}
    return plan


def wide_plan(count: int, *, max_in_flight: int | None, run_id: str = "structures-wide",
              outside_receiver: Any = None) -> dict[str, Any]:
    """One section with ``count`` single-generator structures.

    With ``outside_receiver`` every W element routes to that Outside Generator.
    """
    ids = [f"W{index}" for index in range(1, count + 1)]
    structures = {
        f"P{index}": {"element_ids": [element_id], "execution_plan": [
            {"step_id": "cycle", "type": "element_cycle", "element_ids": [element_id],
             "action": "dock_and_send"}]}
        for index, element_id in enumerate(ids, start=1)
    }
    run_config: dict[str, Any] = {
        "run_id": run_id, "seed": 5, "decision_points": 1, "ticks_per_decision_point": 1,
        "execution_plan": [{"step_id": "wide", "type": "structure_section",
                            "structure_ids": list(structures)}],
        "reflection_ingestion": {"enabled": False},
    }
    if max_in_flight is not None:
        run_config["structure_execution"] = {"max_in_flight_llm_calls": max_in_flight}
    all_ids = ids + ([outside_receiver] if outside_receiver is not None else [])
    network = ({"signaling_payload_batch": [route(element_id, outside_receiver) for element_id in ids]}
               if outside_receiver is not None else {})
    return {
        "elements": [generator(element_id) for element_id in all_ids],
        "abm": {"access_level": {element_id: "none" for element_id in all_ids}},
        "network": network, "lifecycle": {"rules": []},
        "structures": structures, "run_config": run_config,
    }


def _activation_coordinates(prompt: str | None) -> tuple[int, int] | None:
    """(decision point, tick) the processor clock gave this Generator call."""
    if not prompt:
        return None
    decoder = json.JSONDecoder()
    for index, character in enumerate(prompt):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(prompt[index:])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("activation_context"), dict):
            context = value["activation_context"]
            return int(context["current_decision_point"]), int(context["current_tick"])
    return None


class CountingEncoder:
    """Fake local encoder shared by every Agent registry; counts dispatches."""

    def __init__(self, delay: float = 0.4) -> None:
        self.delay = delay
        self.lock = threading.Lock()
        self.calls: list[tuple[str, ...]] = []

    def encode(self, texts, **_kwargs):
        import numpy as np

        with self.lock:
            self.calls.append(tuple(texts))
        time.sleep(self.delay)            # long enough for the peer lane to ask too
        return np.ones((len(texts), 4), dtype=np.float32)


class ScriptedProvider:
    """Generator-shaped scripted replies with in-flight instrumentation.

    ``routes[element]`` names the receiver an element docks to; elements
    without a route answer ``no_action`` after one planner call. ``holds``
    maps ``(element, role)`` to a predicate; the call stays open until the
    predicate holds (checked against this provider) or ``hold_timeout``.
    """

    def __init__(self, routes: dict[Any, Any] | None = None, *, delay: float = 0.0,
                 hold_timeout: float = 5.0) -> None:
        self.routes = dict(routes or {})
        self.delay = delay
        self.hold_timeout = hold_timeout
        self.holds: dict[tuple[Any, str], Callable[["ScriptedProvider"], bool]] = {}
        self.fail_once: set[tuple[Any, str]] = set()
        self.cond = threading.Condition()
        self.in_flight = 0
        self.peak = 0
        self.events: list[tuple[str, Any, str, int]] = []
        self.engine_probe: Callable[[], int] | None = None
        self.coordinates: dict[tuple[Any, str], list[tuple[int, int]]] = {}
        self.engine_running_samples: list[int] = []
        # Calls from ``agent_ids`` are answered by these role callables
        # (payload -> reply dict); role names overlap with Generator roles.
        self.agent_roles: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self.agent_ids: set[Any] = set()

    # -------------------------------------------------------------- queries
    def started(self, element_id: Any, role: str) -> bool:
        return any(kind == "start" and eid == element_id and r == role for kind, eid, r, _ in self.events)

    def ended(self, element_id: Any, role: str) -> bool:
        return any(kind == "end" and eid == element_id and r == role for kind, eid, r, _ in self.events)

    def index(self, kind: str, element_id: Any, role: str) -> int:
        for position, (event_kind, eid, r, _) in enumerate(self.events):
            if event_kind == kind and eid == element_id and r == role:
                return position
        raise AssertionError(f"No {kind} event for {element_id}/{role}: {self.events}")

    def calls(self) -> Counter:
        return Counter((eid, role) for kind, eid, role, _ in self.events if kind == "start")

    # -------------------------------------------------------------- replies
    def reply(self, element_id: Any, role: str) -> dict[str, Any]:
        receiver = self.routes.get(element_id)
        if role == "planner":
            if receiver is None:
                return {"decision": {"status": "no_action", "objective": None,
                                     "reason": f"Nothing to do for {element_id}."}}
            return {"decision": {"status": "action_required", "objective": f"Notify {receiver}.",
                                 "reason": "Relay the notice."}}
        if role == "responder":
            return {"tool_plan": {"tasks": [{"tool_task_id": "GT1", "receiver_id": receiver,
                                             "instruction": f"Notify {receiver}."}]}}
        if role == "tool":
            return {"tool": {"receiver_id": receiver, "content": [f"Notice from {element_id}"]}}
        raise AssertionError(f"Unscripted role {role!r} for {element_id!r}")

    def call(self, element_id: Any, role: str, prompt: str | None = None) -> str:
        key = (element_id, role)
        coordinates = _activation_coordinates(prompt)
        with self.cond:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.events.append(("start", element_id, role, self.in_flight))
            if coordinates is not None:
                self.coordinates.setdefault(key, []).append(coordinates)
            if self.engine_probe is not None:
                self.engine_running_samples.append(self.engine_probe())
            self.cond.notify_all()
        try:
            predicate = self.holds.get(key)
            if predicate is not None:
                deadline = time.monotonic() + self.hold_timeout
                with self.cond:
                    while not predicate(self) and time.monotonic() < deadline:
                        self.cond.wait(0.02)
            if self.delay:
                time.sleep(self.delay)
            if key in self.fail_once:
                self.fail_once.discard(key)
                from simulation_engine.llm.prepared_transport import ProviderTransportError
                raise ProviderTransportError("scripted outage", status_code=503)
            if element_id in self.agent_ids:
                return json.dumps(self.agent_roles[role]({"prompt": prompt or ""}))
            return json.dumps(self.reply(element_id, role))
        finally:
            with self.cond:
                self.in_flight -= 1
                self.events.append(("end", element_id, role, self.in_flight))
                self.cond.notify_all()


def install_scripted_llm(engine: Any, provider: ScriptedProvider, *,
                         provider_for_role: Callable[[str], str] = lambda role: "openrouter") -> None:
    """Replace router materialization with scripted role callables.

    Each role callable goes through the processor's own ``_continuation_wrap_role``
    exactly as router-materialized callables do (gate in legacy mode, ledger
    with a recorded transport in continuation mode).
    """

    def base(role: str) -> Any:
        def call(payload: Any, *args: Any, **kwargs: Any) -> str:
            prompt = payload.get("prompt") if isinstance(payload, dict) else payload
            return provider.call(current_element_id(), role, prompt if isinstance(prompt, str) else None)
        call.provider_name = provider_for_role(role)
        call.continuation_transport = ScriptedTransport(provider, role, provider_for_role(role))
        return call

    def materialize() -> None:
        engine.generator_llms = {role: engine._continuation_wrap_role(role, base(role)) for role in GENERATOR_ROLES}
        engine.agent_llms = {role: engine._continuation_wrap_role(role, base(role)) for role in AGENT_ROLES}
        engine.generator_llm = engine.generator_llms["planner"]
        engine.llm = engine.generator_llm

    engine.materialize_llm = materialize


class ScriptedTransport(StaticPreparedTransport):
    """Recorded transport for continuation runs; identity travels in the
    journaled payload so a re-dispatch after Continue reaches the same script."""

    def __init__(self, provider: ScriptedProvider, role: str, provider_name: str) -> None:
        super().__init__(provider_name=provider_name)
        self.scripted = provider
        self.role = role

    def prepare(self, prompt: str, *, system_message: str = "", request_kwargs: dict | None = None):
        kwargs = dict(request_kwargs or {})
        element_id = current_element_id()
        kwargs["metadata"] = {"scripted_element": [type(element_id).__name__, element_id]}
        return super().prepare(prompt, system_message=system_message, request_kwargs=kwargs)

    def dispatch(self, prepared: Any) -> DispatchResult:
        kind, value = prepared.payload["metadata"]["scripted_element"]
        element_id = int(value) if kind == "int" else value
        body = self.scripted.call(element_id, self.role, prepared.payload["messages"][1]["content"])
        return DispatchResult({"choices": [{"message": {"content": body}}]})


def make_engine(plan: dict[str, Any], tmp_path: Path, provider: ScriptedProvider, *,
                provider_for_role: Callable[[str], str] | None = None, **kwargs: Any) -> Any:
    engine = runtime.processor(copy.deepcopy(plan), artifact_repo_root=tmp_path,
                               terminal_trace=False, **kwargs)
    install_scripted_llm(engine, provider,
                         provider_for_role=provider_for_role or (lambda role: "openrouter"))
    return engine


@contextlib.contextmanager
def continuation_engine(plan: dict[str, Any], root: Path, provider: ScriptedProvider, *,
                        provider_for_role: Callable[[str], str] | None = None,
                        lineage: str = "structures", session: str = "fixture"):
    """In-process continuation run: durable store, controller, ledger-wrapped roles."""
    from simulation_engine.continuation.controller import ContinuationController
    from simulation_engine.continuation.store import ContinuationStore

    root.mkdir(parents=True, exist_ok=True)
    with ContinuationStore(root / "store.db") as store:
        store.initialize_lineage(lineage, plan["run_config"]["run_id"])
        if store.owner_session():
            store.clear_owner_session(evidence={"reason": "fixture_previous_session"})
        store.begin_owner_session({"session_id": session})
        store.bind_epoch(store.epoch())
        controller = ContinuationController(
            store, lineage_id=lineage, engine_root=Path(runtime.__file__).parents[1],
            backup_per_barrier=False)
        engine = make_engine(plan, root / "output", provider, provider_for_role=provider_for_role,
                             continuation=controller)
        yield engine, store


def ledger_counts(store: Any) -> dict[str, Any]:
    """Row counts proving each journaled request was answered and applied once."""
    query = lambda sql: [tuple(row) for row in store._conn.execute(sql).fetchall()]
    return {
        "invocations": query("SELECT COUNT(*) FROM invocations")[0][0],
        "requests": query("SELECT COUNT(*) FROM requests")[0][0],
        "responses": query("SELECT COUNT(*) FROM responses")[0][0],
        "attempts_per_request": dict(query(
            "SELECT request_id, COUNT(*) FROM transport_attempts GROUP BY request_id")),
        "stage_status": dict(query("SELECT status, COUNT(*) FROM stages GROUP BY status")),
        "requests_per_invocation": dict(query(
            "SELECT invocation_id, COUNT(*) FROM requests GROUP BY invocation_id")),
    }
