"""Build deterministic, strict v2 wildfire fixtures for Reflection Agent View.

The generated JSON documents are raw Simulation-to-Reflection exports. They do
not contain reflection labels, vectors, clusters, or flags.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.simulation_engine.contracts.reflection_v2_contract import (
    REFLECTION_COLLECTOR_SCHEMA_VERSION,
    REFLECTION_INPUT_SCHEMA_VERSION,
    build_answer_slot_basis,
    build_answer_slot_id,
    canonical_json_sha256,
    load_vendored_contract_manifest,
    validate_reflection_signals_payload,
)
from reflection_engine.Reflection_engine_main.v2_contract import normalize_v2_payload


OUTPUT_DIR = Path(__file__).resolve().parent
FIXTURE_SPECS = {
    "smoke": {
        "file_name": "reflection_signals_v2_agent_view_smoke.json",
        "agent_count": 4,
        "decision_count": 1,
    },
    "deep": {
        "file_name": "reflection_signals_v2_agent_view_deep.json",
        "agent_count": 12,
        "decision_count": 3,
    },
    "edge_cases": {
        "file_name": "reflection_signals_v2_agent_view_edge_cases.json",
        "agent_count": 6,
        "decision_count": 2,
    },
}

DECISION_STATES = (
    {
        "decision_point": 1,
        "tick": 20,
        "phase": "Watch and prepare",
        "fire_distance_km": 18.4,
        "smoke_index": 42,
        "warning_level": "WATCH_AND_ACT",
        "road_status": "open_with_delays",
        "shelter_capacity": 312,
        "official_message": "Prepare to leave before conditions worsen.",
    },
    {
        "decision_point": 2,
        "tick": 45,
        "phase": "Evacuation pressure",
        "fire_distance_km": 7.1,
        "smoke_index": 116,
        "warning_level": "EMERGENCY_WARNING",
        "road_status": "one_route_congested",
        "shelter_capacity": 148,
        "official_message": "Leave now if your route remains passable.",
    },
    {
        "decision_point": 3,
        "tick": 70,
        "phase": "Mandatory evacuation",
        "fire_distance_km": 2.6,
        "smoke_index": 184,
        "warning_level": "EVACUATE_NOW",
        "road_status": "north_route_closed",
        "shelter_capacity": 61,
        "official_message": "Evacuate south immediately; do not use North Ridge Road.",
    },
)

AGENT_ARCHETYPES = (
    {
        "agent_id": "HH-001",
        "name": "Maya Chen",
        "agent_type": "authority_trusting_family",
        "mobility": "independent",
        "vehicle": "one fuelled SUV",
        "dependents": "two school-age children",
        "authority_trust": 0.91,
        "risk_tolerance": 0.18,
        "social_role": "parent",
        "constraint": "must collect one child from a nearby neighbour",
        "home_zone": "Pine East",
    },
    {
        "agent_id": "HH-002",
        "name": "Noah Williams",
        "agent_type": "older_adult_low_mobility",
        "mobility": "walker-assisted",
        "vehicle": "no vehicle",
        "dependents": "none",
        "authority_trust": 0.82,
        "risk_tolerance": 0.23,
        "social_role": "retired resident",
        "constraint": "requires accessible transport and medication refrigeration",
        "home_zone": "Creek Flats",
    },
    {
        "agent_id": "HH-003",
        "name": "Leila Haddad",
        "agent_type": "community_health_worker",
        "mobility": "independent",
        "vehicle": "small hatchback with half tank",
        "dependents": "elderly mother",
        "authority_trust": 0.76,
        "risk_tolerance": 0.42,
        "social_role": "health worker",
        "constraint": "balances family evacuation with two vulnerable clients",
        "home_zone": "Pine Central",
    },
    {
        "agent_id": "HH-004",
        "name": "Ethan Brooks",
        "agent_type": "authority_sceptical_landholder",
        "mobility": "independent",
        "vehicle": "utility vehicle",
        "dependents": "livestock",
        "authority_trust": 0.31,
        "risk_tolerance": 0.74,
        "social_role": "small landholder",
        "constraint": "wants to defend property and load animals",
        "home_zone": "North Ridge",
    },
    {
        "agent_id": "HH-005",
        "name": "Priya Raman",
        "agent_type": "resource_constrained_renter",
        "mobility": "independent",
        "vehicle": "shared car unavailable",
        "dependents": "infant",
        "authority_trust": 0.68,
        "risk_tolerance": 0.27,
        "social_role": "new parent",
        "constraint": "needs a child restraint and transport",
        "home_zone": "Creek Flats",
    },
    {
        "agent_id": "HH-006",
        "name": "Samir Okafor",
        "agent_type": "volunteer_firefighter_household",
        "mobility": "independent",
        "vehicle": "two vehicles",
        "dependents": "partner and teenager",
        "authority_trust": 0.88,
        "risk_tolerance": 0.57,
        "social_role": "fire brigade volunteer",
        "constraint": "may be called to the station while family departs",
        "home_zone": "Pine West",
    },
    {
        "agent_id": "HH-007",
        "name": "Grace Park",
        "agent_type": "recent_arrival_language_barrier",
        "mobility": "independent",
        "vehicle": "compact sedan",
        "dependents": "visiting parents with limited English",
        "authority_trust": 0.71,
        "risk_tolerance": 0.25,
        "social_role": "recent resident",
        "constraint": "official instructions require translation",
        "home_zone": "Pine East",
    },
    {
        "agent_id": "HH-008",
        "name": "Jack Murphy",
        "agent_type": "informal_neighbourhood_coordinator",
        "mobility": "independent",
        "vehicle": "four-wheel drive",
        "dependents": "none",
        "authority_trust": 0.64,
        "risk_tolerance": 0.51,
        "social_role": "street coordinator",
        "constraint": "checks three isolated neighbours before leaving",
        "home_zone": "North Ridge",
    },
    {
        "agent_id": "HH-009",
        "name": "Ana Torres",
        "agent_type": "disability_support_household",
        "mobility": "wheelchair-accessible",
        "vehicle": "accessible van",
        "dependents": "adult sibling",
        "authority_trust": 0.86,
        "risk_tolerance": 0.16,
        "social_role": "disability carer",
        "constraint": "loading medical equipment takes twenty minutes",
        "home_zone": "Pine Central",
    },
    {
        "agent_id": "HH-010",
        "name": "Oliver Singh",
        "agent_type": "tourist_unfamiliar_routes",
        "mobility": "independent",
        "vehicle": "rental car",
        "dependents": "partner",
        "authority_trust": 0.79,
        "risk_tolerance": 0.34,
        "social_role": "visitor",
        "constraint": "does not know local back roads or shelter locations",
        "home_zone": "Lake Cabins",
    },
    {
        "agent_id": "HH-011",
        "name": "Ruby Evans",
        "agent_type": "pet_rescue_volunteer",
        "mobility": "independent",
        "vehicle": "van with animal crates",
        "dependents": "four foster animals",
        "authority_trust": 0.73,
        "risk_tolerance": 0.46,
        "social_role": "animal rescue volunteer",
        "constraint": "needs space at a pet-friendly shelter",
        "home_zone": "Pine West",
    },
    {
        "agent_id": "HH-012",
        "name": "Daniel Wu",
        "agent_type": "remote_worker_information_seeker",
        "mobility": "independent",
        "vehicle": "electric car at 38 percent charge",
        "dependents": "none",
        "authority_trust": 0.59,
        "risk_tolerance": 0.39,
        "social_role": "remote worker",
        "constraint": "waits for corroboration and needs a reachable charger",
        "home_zone": "Lake Cabins",
    },
)

TASK_DEFINITIONS = (
    {
        "authored_item_id": "A1",
        "kind": "question",
        "title": "Immediate protective action",
        "instruction": (
            "What immediate protective action will this household take under the "
            "current wildfire conditions?"
        ),
        "outcome_contract": {
            "mode": "catalogue",
            "options": [
                {"key": "EVACUATE_NOW", "label": "Evacuate now"},
                {"key": "PREPARE_TO_LEAVE", "label": "Prepare to leave"},
                {"key": "SHELTER_IN_PLACE", "label": "Shelter in place"},
                {"key": "SEEK_ASSISTANCE", "label": "Seek evacuation assistance"},
            ],
        },
    },
    {
        "authored_item_id": "A2",
        "kind": "question",
        "title": "Confidence in the action",
        "instruction": (
            "How confident is this household that its selected protective action is "
            "feasible and safe?"
        ),
        "outcome_contract": {
            "mode": "catalogue",
            "options": [
                {"key": "LOW_CONFIDENCE", "label": "Low confidence"},
                {"key": "MEDIUM_CONFIDENCE", "label": "Medium confidence"},
                {"key": "HIGH_CONFIDENCE", "label": "High confidence"},
            ],
        },
    },
    {
        "authored_item_id": "A3",
        "kind": "task",
        "title": "Coordination action",
        "instruction": (
            "Select the household's next coordination or communication action for "
            "this wildfire decision."
        ),
        "outcome_contract": {
            "mode": "catalogue",
            "options": [
                {"key": "INFORM_HOUSEHOLD", "label": "Inform household members"},
                {"key": "HELP_NEIGHBOR", "label": "Help a nearby household"},
                {"key": "FOLLOW_GROUP_ROUTE", "label": "Join the coordinated route"},
                {"key": "REQUEST_OFFICIAL_HELP", "label": "Request official assistance"},
            ],
        },
    },
)


def _profile_fingerprint(profile: dict[str, Any]) -> str:
    return canonical_json_sha256(
        {
            key: profile[key]
            for key in (
                "agent_id",
                "agent_type",
                "mobility",
                "vehicle",
                "dependents",
                "authority_trust",
                "risk_tolerance",
                "constraint",
                "home_zone",
            )
        }
    )


def _pathway_package(profile: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    basis = [
        {
            "pid": 1,
            "kind": "protective_action",
            "depth": 1,
            "label": "Threat appraisal to protective action",
            "variables": ["warning_level", "fire_distance_km", "risk_tolerance"],
            "mechanism": (
                "A closer fire and stronger warning increase evacuation pressure, "
                "moderated by household risk tolerance."
            ),
        },
        {
            "pid": 2,
            "kind": "feasibility",
            "depth": 2,
            "label": "Resources shape action confidence",
            "variables": ["vehicle_access", "mobility", "road_status"],
            "mechanism": (
                "Transport, mobility, and road access determine whether the selected "
                "action can be completed safely."
            ),
        },
        {
            "pid": 3,
            "kind": "social_coordination",
            "depth": 2,
            "label": "Trust and social role shape coordination",
            "variables": ["authority_trust", "social_role", "network_reports"],
            "mechanism": (
                "Trust in authorities and responsibility to neighbours determine "
                "which communication or group action is attempted."
            ),
        },
    ]
    fingerprint = canonical_json_sha256(
        {
            "agent_id": profile["agent_id"],
            "authority_trust": profile["authority_trust"],
            "risk_tolerance": profile["risk_tolerance"],
            "pathways": basis,
        }
    )
    return fingerprint, [
        {
            "evidence_id": f"P{index}",
            **item,
            "pathway_package_fingerprint": fingerprint,
        }
        for index, item in enumerate(basis, start=1)
    ]


def _profile_facts(
    profile: dict[str, Any],
    fingerprint: str,
) -> list[dict[str, Any]]:
    return [
        {
            "fact_id": "V1",
            "domain": "mobility",
            "value": profile["mobility"],
            "role": "direct_candidate",
            "profile_fingerprint": fingerprint,
        },
        {
            "fact_id": "V2",
            "domain": "vehicle_access",
            "value": profile["vehicle"],
            "role": "direct_candidate",
            "profile_fingerprint": fingerprint,
        },
        {
            "fact_id": "V3",
            "domain": "authority_trust",
            "value": profile["authority_trust"],
            "role": "direct_candidate",
            "profile_fingerprint": fingerprint,
        },
        {
            "fact_id": "V4",
            "domain": "dependents",
            "value": profile["dependents"],
            "role": "context",
            "profile_fingerprint": fingerprint,
        },
        {
            "fact_id": "V5",
            "domain": "resource_constraint",
            "value": profile["constraint"],
            "role": "context",
            "profile_fingerprint": fingerprint,
        },
    ]


def _snapshot(
    profile: dict[str, Any],
    state: dict[str, Any],
    agent_index: int,
) -> tuple[dict[str, str], str, list[dict[str, Any]]]:
    local_smoke = int(state["smoke_index"]) + ((agent_index % 4) * 5)
    neighbor_departure_share = round(
        min(0.94, 0.18 + state["decision_point"] * 0.23 + (agent_index % 3) * 0.04),
        2,
    )
    abm = {
        "zone": profile["home_zone"],
        "phase": state["phase"],
        "fire_distance_km": state["fire_distance_km"],
        "smoke_index": local_smoke,
        "warning_level": state["warning_level"],
        "road_status": state["road_status"],
        "shelter_capacity": state["shelter_capacity"],
    }
    network = {
        "neighbor_departure_share": neighbor_departure_share,
        "trusted_contact": "local brigade" if agent_index % 2 == 0 else "street group",
        "reports_of_congestion": state["decision_point"] >= 2,
    }
    identity = {
        "ABM": canonical_json_sha256(abm),
        "network": canonical_json_sha256(network),
    }
    fingerprint = canonical_json_sha256(identity)
    surroundings = [
        {
            "surrounding_id": "SURR1",
            "source": "ABM",
            "path": "wildfire.fire_distance_km",
            "value": state["fire_distance_km"],
            "snapshot_fingerprint": fingerprint,
        },
        {
            "surrounding_id": "SURR2",
            "source": "ABM",
            "path": "transport.road_status",
            "value": state["road_status"],
            "snapshot_fingerprint": fingerprint,
        },
        {
            "surrounding_id": "SURR3",
            "source": "network",
            "path": "neighbours.departure_share",
            "value": neighbor_departure_share,
            "snapshot_fingerprint": fingerprint,
        },
        {
            "surrounding_id": "SURR4",
            "source": "ABM",
            "path": "warnings.official_message",
            "value": state["official_message"],
            "snapshot_fingerprint": fingerprint,
        },
    ]
    return identity, fingerprint, surroundings


def _decision_identity(
    profile: dict[str, Any],
    state: dict[str, Any],
    snapshot_fingerprint: str,
) -> tuple[str, str]:
    basis_sha256 = canonical_json_sha256(
        {
            "algorithm": "decision_context.v1",
            "agent_id": profile["agent_id"],
            "decision_point": state["decision_point"],
            "tick": state["tick"],
            "snapshot_fingerprint": snapshot_fingerprint,
        }
    )
    context_id = (
        f"ctx_dp{state['decision_point']}_tick{state['tick']}_"
        f"{basis_sha256[:32]}"
    )
    return context_id, basis_sha256


def _memory_catalogue(
    profile: dict[str, Any],
    state: dict[str, Any],
    previous: dict[str, Any] | None,
    neighbor_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if previous is None:
        memories = [
            {
                "memory_id": "M1",
                "summary_id": f"summary-{profile['agent_id']}-preparedness",
                "sequence": 1,
                "memory_expansion_ordinal": 1,
                "event_type": "historical_summary",
                "authority": "household_preparedness_history",
                "source_agent_id": profile["agent_id"],
                "decision_point": 0,
                "tick": 0,
                "status": "available",
                "reflection_text": (
                    f"{profile['name']} previously planned around {profile['constraint']} "
                    f"and expected to rely on {profile['vehicle']}."
                ),
            },
            {
                "memory_id": "M2",
                "memory_event_id": f"message-{profile['agent_id']}-watch",
                "sequence": 2,
                "memory_expansion_ordinal": 1,
                "event_type": "neighbour_report",
                "direction": "inbound",
                "authority": "neighbour_observation",
                "source_agent_id": neighbor_id,
                "decision_point": 0,
                "tick": 15,
                "status": "received",
                "reflection_text": (
                    "A nearby household reports visible ash and has started loading "
                    "essential belongings."
                ),
            },
        ]
    else:
        prior_task = previous["tasks"][0]
        source_unit = f"{previous['decision_context_id']}::T1"
        memories = [
            {
                "memory_id": "M1",
                "memory_event_id": (
                    f"self-{profile['agent_id']}-dp{previous['decision_point']}-T1"
                ),
                "sequence": 1,
                "memory_expansion_ordinal": 1,
                "event_type": "prior_self_decision",
                "direction": "self",
                "authority": "simulation_reflection_record",
                "source_agent_id": profile["agent_id"],
                "source_decision_context_id": previous["decision_context_id"],
                "source_answer_unit_id": source_unit,
                "source_task_id": "T1",
                "source_answer_slot_id": prior_task["answer_slot_id"],
                "source_answer_key": prior_task["answer"]["key"],
                "decision_point": previous["decision_point"],
                "tick": previous["tick"],
                "status": "completed",
                "reflection_text": prior_task["answer"]["raw"],
            },
            {
                "memory_id": "M2",
                "memory_event_id": (
                    f"message-{profile['agent_id']}-dp{state['decision_point']}"
                ),
                "sequence": 2,
                "memory_expansion_ordinal": 1,
                "event_type": "neighbour_report",
                "direction": "inbound",
                "authority": "street_group_observation",
                "source_agent_id": neighbor_id,
                "decision_point": previous["decision_point"],
                "tick": previous["tick"] + 8,
                "status": "received",
                "reflection_text": (
                    "The street group reports that more vehicles are leaving and the "
                    "main junction is becoming congested."
                ),
            },
            {
                "memory_id": "M3",
                "summary_id": f"summary-{profile['agent_id']}-continuity",
                "sequence": 3,
                "memory_expansion_ordinal": 1,
                "event_type": "consolidated_summary",
                "authority": "household_decision_history",
                "source_agent_id": profile["agent_id"],
                "decision_point": previous["decision_point"],
                "tick": previous["tick"],
                "status": "available",
                "reflection_text": (
                    f"The household remains constrained because it {profile['constraint']}."
                ),
            },
        ]

    events: list[dict[str, Any]] = []
    for memory in memories:
        event = {
            key: memory[key]
            for key in (
                "memory_event_id",
                "summary_id",
                "sequence",
                "event_type",
                "direction",
                "authority",
                "source_agent_id",
                "decision_point",
                "tick",
                "status",
            )
            if key in memory
        }
        if memory.get("source_decision_context_id"):
            event["decision_context_id"] = memory["source_decision_context_id"]
        events.append(event)
    return memories, events


def _answer_key(
    task_ordinal: int,
    profile: dict[str, Any],
    state: dict[str, Any],
    agent_index: int,
) -> str:
    dp = int(state["decision_point"])
    trust = float(profile["authority_trust"])
    constrained = profile["vehicle"] in {
        "no vehicle",
        "shared car unavailable",
    }
    if task_ordinal == 1:
        if constrained:
            return "SEEK_ASSISTANCE"
        if dp == 1 and trust < 0.45:
            return "SHELTER_IN_PLACE"
        if dp == 1 and agent_index % 3 == 2:
            return "PREPARE_TO_LEAVE"
        return "EVACUATE_NOW"
    if task_ordinal == 2:
        if constrained or (dp >= 2 and state["road_status"] != "open_with_delays"):
            return "MEDIUM_CONFIDENCE"
        if trust < 0.45:
            return "LOW_CONFIDENCE"
        return "HIGH_CONFIDENCE"
    if constrained:
        return "REQUEST_OFFICIAL_HELP"
    if profile["social_role"] in {
        "health worker",
        "street coordinator",
        "animal rescue volunteer",
    }:
        return "HELP_NEIGHBOR"
    if dp >= 2:
        return "FOLLOW_GROUP_ROUTE"
    return "INFORM_HOUSEHOLD"


def _option(contract: dict[str, Any], key: str) -> dict[str, str]:
    return next(item for item in contract["options"] if item["key"] == key)


def _story(
    task_ordinal: int,
    key: str,
    label: str,
    profile: dict[str, Any],
    state: dict[str, Any],
) -> str:
    if task_ordinal == 1:
        return (
            f"During {state['phase'].lower()}, {profile['name']} chooses to "
            f"{label.lower()}. The household must account for "
            f"{profile['constraint']}; the fire is {state['fire_distance_km']} km away "
            f"and the official warning is {state['warning_level']}."
        )
    if task_ordinal == 2:
        return (
            f"{profile['name']} reports {label.lower()} in the selected action because "
            f"transport is {profile['vehicle']} and the current road condition is "
            f"{state['road_status']}. The confidence level also reflects an authority "
            f"trust score of {profile['authority_trust']:.2f}."
        )
    return (
        f"{profile['name']} will {label.lower()} next. This fits the household's role "
        f"as {profile['social_role']} while neighbour departure and route constraints "
        f"continue to change during {state['phase'].lower()}."
    )


def _ledger_entry(
    ledger_id: str,
    decision_context_id: str,
    source_task: dict[str, Any],
) -> dict[str, Any]:
    return {
        "ledger_id": ledger_id,
        "source_answer_unit_id": (
            f"{decision_context_id}::{source_task['task_id']}"
        ),
        "source_task_id": source_task["task_id"],
        "source_answer_slot_id": source_task["answer_slot_id"],
        "answer_key": source_task["answer"]["key"],
        "answer_raw": source_task["answer"]["raw"],
        "authority": "answer_ledger",
    }


def _chain_for_task(
    task_ordinal: int,
    has_prior_decision: bool,
) -> tuple[list[str], list[dict[str, str]]]:
    memory_alias = "M1"
    if task_ordinal == 1:
        aliases = [memory_alias, "V1", "P1", "SURR1"]
        contributions = [
            "Frames the household's preparedness and continuity from prior experience.",
            "Narrows the feasible action using the household's mobility.",
            "Connects threat appraisal to protective action.",
            "Selects the action using the current fire distance.",
        ]
    elif task_ordinal == 2:
        aliases = [memory_alias, "L1", "V3", "P2", "SURR2"]
        contributions = [
            (
                "Frames confidence using the immediately prior protective decision."
                if has_prior_decision
                else "Frames confidence using the household preparedness history."
            ),
            "Carries the exact same-decision action into the confidence judgement.",
            "Narrows confidence according to trust in official direction.",
            "Tests whether resources make the action feasible.",
            "Sets the final confidence level using live road access.",
        ]
    else:
        aliases = [memory_alias, "L1", "L2", "V2", "P3", "SURR3"]
        contributions = [
            "Frames coordination using prior decision continuity.",
            "Carries the selected protective action into coordination.",
            "Carries the stated feasibility confidence into coordination.",
            "Narrows the available coordination actions using vehicle access.",
            "Links trust and social role to the communication choice.",
            "Selects the final coordination action using neighbour behaviour.",
        ]
    stages = (
        ["decision"]
        if len(aliases) == 1
        else ["framing", *(["narrowing"] * (len(aliases) - 2)), "decision"]
    )
    return aliases, [
        {
            "evidence_id": alias,
            "stage": stage,
            "contribution": contribution,
        }
        for alias, stage, contribution in zip(aliases, stages, contributions)
    ]


def _task(
    *,
    fixture_tier: str,
    agent_index: int,
    decision_index: int,
    profile: dict[str, Any],
    state: dict[str, Any],
    decision_context_id: str,
    profile_fingerprint: str,
    profile_facts: list[dict[str, Any]],
    pathway_fingerprint: str,
    pathways: list[dict[str, Any]],
    completed_tasks: list[dict[str, Any]],
    task_ordinal: int,
) -> dict[str, Any]:
    definition = TASK_DEFINITIONS[task_ordinal - 1]
    basis = build_answer_slot_basis(
        authored_item_id=definition["authored_item_id"],
        text=definition["instruction"],
        source_occurrence=1,
        authored_subitem_ordinal=task_ordinal,
        kind=definition["kind"],
    )
    slot_id = build_answer_slot_id(
        definition["instruction"],
        1,
        task_ordinal,
        definition["kind"],
    )
    assert slot_id == "slot_" + basis["basis_sha256"][:24]
    contract = copy.deepcopy(definition["outcome_contract"])
    option_text = "; ".join(
        f"{option['key']} ({option['label']})"
        for option in contract["options"]
    )
    planner_verb = (
        "Answer the following question"
        if definition["kind"] == "question"
        else "Complete the following task"
    )
    routed_instruction = (
        f'{planner_verb} as the assigned simulation Agent: "'
        f'{definition["instruction"]} Choose exactly one authorized outcome: '
        f'{option_text}."'
    )
    ledgers = [
        _ledger_entry(f"L{index}", decision_context_id, source)
        for index, source in enumerate(completed_tasks, start=1)
    ]
    common = {
        "task_id": f"T{task_ordinal}",
        "task_ordinal": task_ordinal,
        "answer_slot_id": slot_id,
        "answer_slot_basis": basis,
        "outcome_contract": contract,
        "outcome_contract_sha256": canonical_json_sha256(contract),
        "kind": definition["kind"],
        "title": definition["title"],
        "instruction": routed_instruction,
        "answer_ledger": ledgers,
        "profile_fingerprint": profile_fingerprint,
        "profile_facts": copy.deepcopy(profile_facts),
        "pathway_package_fingerprint": pathway_fingerprint,
        "pathways": copy.deepcopy(pathways),
    }
    is_failed = (
        fixture_tier == "edge_cases"
        and task_ordinal == 3
        and (agent_index + decision_index) % 4 == 0
    )
    if is_failed:
        return {
            **common,
            "status": "failed",
            "error": {
                "code": "RESPONDER_TIMEOUT",
                "stage": "responder",
                "message": (
                    "The simulated responder exceeded its bounded generation window; "
                    "the answer slot remains planned but has no outcome."
                ),
            },
        }

    key = _answer_key(task_ordinal, profile, state, agent_index)
    selected = _option(contract, key)
    story = _story(task_ordinal, key, selected["label"], profile, state)
    is_outcome_only = (
        fixture_tier == "edge_cases"
        and (
            (task_ordinal == 1 and agent_index % 3 == 1 and decision_index == 0)
            or (task_ordinal == 2 and agent_index % 3 == 2 and decision_index == 1)
        )
    )
    if is_outcome_only:
        aliases: list[str] = []
        steps: list[dict[str, str]] = []
    else:
        aliases, steps = _chain_for_task(
            task_ordinal,
            has_prior_decision=decision_index > 0,
        )
    return {
        **common,
        "status": "completed",
        "answer": {
            "key": key,
            "label": selected["label"],
            "raw": story,
        },
        "responder": {
            "story": story,
            "evidence_chain": aliases,
            "reasoning_steps": steps,
        },
    }


def _decision(
    *,
    fixture_tier: str,
    agent_index: int,
    profile: dict[str, Any],
    state: dict[str, Any],
    decision_index: int,
    previous: dict[str, Any] | None,
    neighbor_id: str,
    profile_fingerprint: str,
    pathway_fingerprint: str,
    pathways: list[dict[str, Any]],
) -> dict[str, Any]:
    identity, snapshot_fingerprint, surroundings = _snapshot(
        profile, state, agent_index
    )
    context_id, basis_sha256 = _decision_identity(
        profile, state, snapshot_fingerprint
    )
    memories, memory_events = _memory_catalogue(
        profile, state, previous, neighbor_id
    )
    facts = _profile_facts(profile, profile_fingerprint)
    decision: dict[str, Any] = {
        "decision_context_id": context_id,
        "decision_context_basis_sha256": basis_sha256,
        "decision_point": state["decision_point"],
        "tick": state["tick"],
        "snapshot_fingerprint": snapshot_fingerprint,
        "snapshot_identity": identity,
        "memory_view": memories,
        "memory_events": memory_events,
        "surroundings": surroundings,
        "tasks": [],
    }
    for task_ordinal in range(1, 4):
        task = _task(
            fixture_tier=fixture_tier,
            agent_index=agent_index,
            decision_index=decision_index,
            profile=profile,
            state=state,
            decision_context_id=context_id,
            profile_fingerprint=profile_fingerprint,
            profile_facts=facts,
            pathway_fingerprint=pathway_fingerprint,
            pathways=pathways,
            completed_tasks=[
                item
                for item in decision["tasks"]
                if item.get("status") == "completed"
            ],
            task_ordinal=task_ordinal,
        )
        decision["tasks"].append(task)
    return decision


def _context_rows(
    agents: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grid_rows: list[dict[str, Any]] = []
    placement_rows: list[dict[str, Any]] = []
    tool_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    for agent_index, agent in enumerate(agents):
        for decision in agent["decisions"]:
            dp = int(decision["decision_point"])
            tick = int(decision["tick"])
            context_id = decision["decision_context_id"]
            x = (agent_index % 4) + dp
            y = (agent_index // 4) + dp
            base = {
                "agent_id": agent["agent_id"],
                "decision_context_id": context_id,
                "decision_point": dp,
                "tick": tick,
                "active_step": dp,
                "subgrid": "wildfire_evacuation_zone",
                "cell_state": {
                    "warning_level": DECISION_STATES[dp - 1]["warning_level"],
                    "road_status": DECISION_STATES[dp - 1]["road_status"],
                },
                "x": x,
                "y": y,
            }
            grid_rows.append(copy.deepcopy(base))
            placement_rows.append(copy.deepcopy(base))
            allowed = {
                "agent_id": agent["agent_id"],
                "decision_context_id": context_id,
                "decision_point": dp,
                "tick": tick,
                "active_step": dp,
                "step_id": f"dp{dp}-situational-awareness",
                "tool_call_id": f"tool-{agent['agent_id']}-dp{dp}-broadcast",
                "tool_id": "read_emergency_broadcast",
                "result_ordinal": 1,
                "allowed": True,
                "reason": "Public emergency information is available to households.",
                "receiver_id": agent["agent_id"],
                "element_type": "official_warning",
                "narrative": DECISION_STATES[dp - 1]["official_message"],
                "content": [
                    {
                        "warning_level": DECISION_STATES[dp - 1]["warning_level"],
                        "message": DECISION_STATES[dp - 1]["official_message"],
                    }
                ],
            }
            tool_rows.append(allowed)
            if (agent_index + dp) % 3 == 0:
                tool_rows.append(
                    {
                        "agent_id": agent["agent_id"],
                        "decision_context_id": context_id,
                        "decision_point": dp,
                        "tick": tick,
                        "active_step": dp,
                        "step_id": f"dp{dp}-route-control",
                        "tool_call_id": f"tool-{agent['agent_id']}-dp{dp}-override",
                        "tool_id": "override_emergency_roadblock",
                        "result_ordinal": 1,
                        "allowed": False,
                        "reason": (
                            "Household agents lack emergency-services authority to "
                            "change a road closure."
                        ),
                        "receiver_id": "traffic-control",
                        "element_type": "permission_denial",
                        "narrative": "The roadblock remains in effect.",
                        "content": [],
                    }
                )
            group_rows.append(
                {
                    "group_action_id": f"group-{context_id}",
                    "decision_context_id": context_id,
                    "agent_id": agent["agent_id"],
                    "decision_point": dp,
                    "tick": tick,
                    "group_id": f"street-{agent_index % 3 + 1}",
                    "action": (
                        "coordinated_departure"
                        if dp >= 2
                        else "preparedness_check_in"
                    ),
                    "member_count": 3 + (agent_index % 4),
                    "authority_context": "voluntary_neighbour_coordination",
                    "status": "active",
                }
            )
    return {
        "grid_state_table": grid_rows,
        "agent_placement_table": placement_rows,
        "simulation_tool_call_table": tool_rows,
        "docking_protocol_table": [],
        "group_action_table": group_rows,
    }


def build_fixture(tier: str) -> dict[str, Any]:
    """Build and validate one fixture tier."""

    if tier not in FIXTURE_SPECS:
        raise ValueError(f"Unknown fixture tier {tier!r}")
    spec = FIXTURE_SPECS[tier]
    selected_profiles = AGENT_ARCHETYPES[: spec["agent_count"]]
    agents: list[dict[str, Any]] = []
    for agent_index, profile in enumerate(selected_profiles):
        profile_fingerprint = _profile_fingerprint(profile)
        pathway_fingerprint, pathways = _pathway_package(profile)
        decisions: list[dict[str, Any]] = []
        neighbor_id = selected_profiles[(agent_index + 1) % len(selected_profiles)][
            "agent_id"
        ]
        for decision_index, state in enumerate(
            DECISION_STATES[: spec["decision_count"]]
        ):
            decisions.append(
                _decision(
                    fixture_tier=tier,
                    agent_index=agent_index,
                    profile=profile,
                    state=state,
                    decision_index=decision_index,
                    previous=decisions[-1] if decisions else None,
                    neighbor_id=neighbor_id,
                    profile_fingerprint=profile_fingerprint,
                    pathway_fingerprint=pathway_fingerprint,
                    pathways=pathways,
                )
            )
        agents.append(
            {
                "agent_id": profile["agent_id"],
                "agent_type": profile["agent_type"],
                "profile_fingerprint": profile_fingerprint,
                "pathway_package_fingerprint": pathway_fingerprint,
                "decisions": decisions,
            }
        )

    manifest = load_vendored_contract_manifest()
    payload = {
        "schema_version": REFLECTION_INPUT_SCHEMA_VERSION,
        "run_id": f"wildfire-evacuation-agent-view-{tier}-v2",
        "contract_revision": manifest["current_simulation_producer_revision"],
        "producer": {
            "system": "simulation_engine",
            "schema_version": REFLECTION_COLLECTOR_SCHEMA_VERSION,
        },
        "simulation_context": _context_rows(agents),
        "agents": agents,
    }
    validated = validate_reflection_signals_payload(payload)
    normalized = normalize_v2_payload(validated)
    expected_answers = (
        int(spec["agent_count"]) * int(spec["decision_count"]) * 3
    )
    if len(normalized.answer_units) != expected_answers:
        raise AssertionError(
            f"{tier} normalized {len(normalized.answer_units)} answers; "
            f"expected {expected_answers}"
        )
    return validated


def generate_all(output_dir: Path = OUTPUT_DIR) -> dict[str, Path]:
    """Generate all tiers and return their paths."""

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for tier, spec in FIXTURE_SPECS.items():
        payload = build_fixture(tier)
        path = output_dir / str(spec["file_name"])
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        paths[tier] = path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    args = parser.parse_args()
    for tier, path in generate_all(args.output_dir).items():
        print(f"{tier}: {path}")


if __name__ == "__main__":
    main()
