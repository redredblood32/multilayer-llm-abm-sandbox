from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_main import comparability_ingestion as ci


def _contract(*keys: str) -> dict:
    return {
        "mode": "catalogue",
        "options": [
            {"key": key, "label": key.replace("_", " ").title()}
            for key in keys
        ],
    }


def _task(
    task_id: str,
    slot: str,
    authored_item_id: str,
    instruction: str,
    contract: dict,
    *,
    ordinal: int = 1,
    authored_text_sha256: str | None = None,
) -> dict:
    if authored_text_sha256 is None:
        authored_text_sha256 = hashlib.sha256(
            f"authored::{authored_item_id}".encode()
        ).hexdigest()
    return {
        "task_id": task_id,
        "task_ordinal": ordinal,
        "answer_slot_id": slot,
        "answer_slot_basis": {
            "authored_item_id": authored_item_id,
            "authored_text_sha256": authored_text_sha256,
            "basis_sha256": hashlib.sha256(slot.encode()).hexdigest(),
        },
        "kind": "question",
        "title": "Descriptive title",
        "instruction": instruction,
        "outcome_contract": contract,
        "status": "completed",
        "answer": {
            "key": contract["options"][0]["key"],
            "label": contract["options"][0]["label"],
            "raw": "A completed answer.",
        },
    }


def _instruction(core: str, contract: dict, *, spaced_colon: bool = False) -> str:
    choices = "; ".join(
        f"{option['key']} ({option['label']})"
        for option in contract["options"]
    )
    colon = " :" if spaced_colon else ":"
    return (
        "Answer the following question as the assigned simulation Agent"
        f'{colon} "{core} Choose exactly one authorized outcome: {choices}."'
    )


def _payload(
    tasks: list[dict],
    *,
    memories: list[dict] | None = None,
    colour: str = "yellow",
) -> dict:
    context_id = "ctx-1"
    return {
        "schema_version": ci.REFLECTION_SCHEMA_VERSION,
        "run_id": "comparability-test",
        "simulation_context": {
            "grid_state_table": [
                {
                    "decision_context_id": context_id,
                    "agent_id": "agent-1",
                    "decision_point": 2,
                    "tick": 1,
                    "cell_state": colour,
                }
            ],
            "agent_placement_table": [],
            "simulation_tool_call_table": [],
            "group_action_table": [],
        },
        "agents": [
            {
                "agent_id": "agent-1",
                "agent_type": "Citizen",
                "decisions": [
                    {
                        "decision_context_id": context_id,
                        "decision_point": 2,
                        "tick": 1,
                        "memory_view": memories or [],
                        "tasks": tasks,
                    }
                ],
            },
            {
                "agent_id": "agent-2",
                "agent_type": "Citizen",
                "decisions": [],
            },
        ],
    }


@pytest.fixture
def repaired_capture(tmp_path: Path) -> Path:
    """Synthetic three-colour capture with a known routing and contact matrix."""
    candidate = _payload([])
    candidate["agents"].clear()
    grid = candidate["simulation_context"]["grid_state_table"]
    grid.clear()
    for n in range(20):
        agent = {"agent_id": f"agent-{n}", "agent_type": "Citizen", "decisions": []}
        candidate["agents"].append(agent)
        for point, colour in enumerate(("blue", "red", "yellow"), 1):
            context_id = f"ctx-{n}-{point}"
            grid.append(dict(decision_context_id=context_id, agent_id=agent["agent_id"],
                             cell_state=colour, decision_point=point, tick=1))
            memories = []
            # Six single-task contacts and eight dual-task contacts.
            if n < (6 if colour == "blue" else 4):
                memories.append(dict(direction="inbound", status="landed", decision_point=point,
                                     tick=1, source_agent_id=f"agent-{(n + 1) % 20}"))
            action = _contract(f"ACT_{colour.upper()}", "WAIT")
            tasks = [_task("T1", "slot-1", "A1", _instruction(f"Act on {colour}?", action), action)]
            if colour != "blue":
                help_action = _contract("YES", "NO")
                tasks.append(_task("T2", "slot-2", "A2", _instruction("Request help?", help_action),
                                   help_action, ordinal=2))
            agent["decisions"].append(dict(decision_context_id=context_id,
                                            decision_point=point, tick=1,
                                            memory_view=memories, tasks=tasks))
    path = tmp_path / "synthetic_capture.json"
    path.write_text(json.dumps({"schema_version": ci.CAPTURE_SCHEMA_VERSION,
                                "run_id": candidate["run_id"],
                                "candidate_reflection_payload": candidate}), encoding="utf-8")
    return path


def test_synthetic_capture_detects_expected_routing_and_contacts(repaired_capture) -> None:
    source_hash = hashlib.sha256(repaired_capture.read_bytes()).hexdigest()
    capture = json.loads(repaired_capture.read_text(encoding="utf-8"))

    indexed_capture = ci.build_comparability_index(capture)
    indexed_candidate = ci.build_comparability_index(
        capture["candidate_reflection_payload"]
    )

    assert indexed_capture["source_schema_version"] == ci.CAPTURE_SCHEMA_VERSION
    assert indexed_candidate["source_schema_version"] == ci.REFLECTION_SCHEMA_VERSION
    assert indexed_capture["counts"] == {
        "action_space_count": 4,
        "agent_count": 20,
        "contacted_decision_context_count": 14,
        "contacted_observation_count": 22,
        "decision_context_count": 60,
        "detected_colour_count": 3,
        "full_task_count": 1,
        "observation_count": 100,
        "routed_task_count": 4,
    }
    assert indexed_capture["detected_colours"] == ["blue", "red", "yellow"]
    for field in (
        "full_task_catalog",
        "routed_task_catalog",
        "action_space_catalog",
        "observations",
    ):
        assert indexed_capture[field] == indexed_candidate[field]

    routes = list(indexed_capture["routed_task_catalog"].values())
    a1_routes = [row for row in routes if row["source_authored_item_id"] == "A1"]
    a2_routes = [row for row in routes if row["source_authored_item_id"] == "A2"]
    assert sorted((row["observed_colours"], row["observation_count"]) for row in a1_routes) == [
        (["blue"], 20),
        (["red"], 20),
        (["yellow"], 20),
    ]
    assert len({row["action_space_id"] for row in a1_routes}) == 3
    assert len(a2_routes) == 1
    assert a2_routes[0]["observed_colours"] == ["red", "yellow"]
    assert a2_routes[0]["observation_count"] == 40
    assert hashlib.sha256(repaired_capture.read_bytes()).hexdigest() == source_hash


def test_catalogue_ids_are_independent_of_input_order(repaired_capture) -> None:
    capture = json.loads(repaired_capture.read_text(encoding="utf-8"))
    candidate = capture["candidate_reflection_payload"]
    reordered = deepcopy(candidate)
    reordered["agents"].reverse()
    for agent in reordered["agents"]:
        agent["decisions"].reverse()
        for decision in agent["decisions"]:
            decision["tasks"].reverse()
    for rows in reordered["simulation_context"].values():
        rows.reverse()

    original = ci.build_comparability_index(candidate)
    changed_order = ci.build_comparability_index(reordered)

    for field in (
        "counts",
        "detected_colours",
        "full_task_catalog",
        "routed_task_catalog",
        "action_space_catalog",
        "observations",
    ):
        assert original[field] == changed_order[field]


def test_text_full_task_and_action_space_normalization_is_stable() -> None:
    assert ci.normalize_identity_text(
        "  CITI\u212aEN  TYPE ", field_name="test", casefold=True
    ) == "citiken type"
    first = ci.build_full_task_identity(" Citizen ")
    second = ci.build_full_task_identity("CITIZEN")
    assert first["full_task_id"] == second["full_task_id"]

    left = ci.normalize_action_space(
        {
            "mode": " Catalogue ",
            "options": [{"key": "YES", "label": "Apply   now"}],
        }
    )
    right = ci.normalize_action_space(
        {
            "mode": "catalogue",
            "options": [{"key": "YES", "label": "APPLY NOW"}],
        }
    )
    assert left["identity_signature"] == right["identity_signature"]


def test_instruction_wording_and_quotation_variants_reuse_one_route() -> None:
    action = _contract("YES", "NO")
    core = "Will you apply for assistance?"
    tasks = [
        _task("T1", "slot-a", "A1", _instruction(core, action), action),
        _task(
            "T2",
            "slot-a",
            "A1",
            _instruction(core, action),
            action,
            ordinal=2,
        ),
        _task(
            "T3",
            "slot-a",
            "A1",
            f'Respond now to: "{core}" Choose exactly one authorized outcome.',
            action,
            ordinal=3,
        ),
        _task(
            "T4",
            "slot-a",
            "A1",
            f"Complete now: {core} Choose exactly one authorized outcome.",
            action,
            ordinal=4,
        ),
    ]

    result = ci.build_comparability_index(_payload(tasks))

    assert result["schema_version"] == "reflection_comparability_index.v2"
    assert result["counts"]["routed_task_count"] == 1
    assert len({row["routed_task_id"] for row in result["observations"]}) == 1
    route = next(iter(result["routed_task_catalog"].values()))
    assert route["algorithm"] == "routed_task_identity.v2"
    assert route["instruction_variants"] == sorted(
        {task["instruction"] for task in tasks}
    )
    assert route["display_label"].startswith("Descriptive title [A1]")


def test_same_core_with_different_action_spaces_creates_distinct_routes() -> None:
    first = _contract("WAIT", "LEAVE")
    second = _contract("YES", "NO")
    core = "What will you do now?"
    payload = _payload(
        [
            _task("T1", "slot-a", "A1", _instruction(core, first), first),
            _task(
                "T2",
                "slot-a",
                "A1",
                _instruction(core, second),
                second,
                ordinal=2,
            ),
        ]
    )

    result = ci.build_comparability_index(payload)

    assert result["counts"]["routed_task_count"] == 2
    assert result["counts"]["action_space_count"] == 2


def test_instruction_is_audit_text_and_never_determines_route_identity() -> None:
    action = _contract("YES", "NO")
    payload = _payload(
        [
            _task(
                "T1",
                "slot-a",
                "A1",
                "This is an arbitrary legacy display instruction.",
                action,
            ),
            _task(
                "T2",
                "slot-a",
                "A1",
                "Different generated wording with no quotation marks.",
                action,
                ordinal=2,
            ),
        ]
    )

    result = ci.build_comparability_index(payload)

    assert result["counts"]["routed_task_count"] == 1


def test_different_answer_slot_provenance_creates_distinct_routes() -> None:
    action = _contract("YES", "NO")
    first = _task("T1", "slot-a", "A1", "First wording", action)
    second = _task(
        "T2",
        "slot-b",
        "A1",
        "First wording",
        action,
        ordinal=2,
    )

    result = ci.build_comparability_index(_payload([first, second]))

    assert result["counts"]["routed_task_count"] == 2


def test_contact_requires_landed_inbound_docking_from_known_other_agent() -> None:
    base = {
        "direction": "inbound",
        "status": "landed",
        "decision_point": 2,
        "tick": 1,
    }
    action = _contract("YES", "NO")
    task = _task(
        "T1",
        "slot-a",
        "A1",
        _instruction("Will you act?", action),
        action,
    )

    contacted = _payload(
        [task], memories=[{**base, "source_agent_id": "agent-2"}]
    )
    generator = _payload(
        [task], memories=[{**base, "source_agent_id": "generator-1"}]
    )
    self_memory = _payload(
        [task], memories=[{**base, "source_agent_id": "agent-1"}]
    )
    future = _payload(
        [task],
        memories=[
            {
                **base,
                "source_agent_id": "agent-2",
                "decision_point": 3,
            }
        ],
    )

    assert ci.build_comparability_index(contacted)["observations"][0][
        "contacted_before_decision"
    ] is True
    for payload in (generator, self_memory, future):
        assert ci.build_comparability_index(payload)["observations"][0][
            "contacted_before_decision"
        ] is False


def test_conflicting_colours_and_identity_collisions_fail_closed() -> None:
    action = _contract("YES", "NO")
    task = _task(
        "T1",
        "slot-a",
        "A1",
        _instruction("Will you act?", action),
        action,
    )
    payload = _payload([task])
    payload["simulation_context"]["agent_placement_table"] = [
        {
            "decision_context_id": "ctx-1",
            "cell_state": "red",
        }
    ]
    with pytest.raises(ci.ComparabilityIngestionError, match="conflicting ABM"):
        ci.build_comparability_index(payload)

    catalogue = {
        "FT_collision": {"signature_sha256": "a" * 64}
    }
    with pytest.raises(ci.ComparabilityIngestionError, match="collision"):
        ci._register_catalogue_record(
            catalogue,
            "FT_collision",
            "b" * 64,
            {"signature_sha256": "b" * 64},
        )


def test_input_is_not_mutated_and_capture_candidate_is_checked() -> None:
    action = _contract("YES", "NO")
    payload = _payload(
        [
            _task(
                "T1",
                "slot-a",
                "A1",
                _instruction("Will you act?", action),
                action,
            )
        ]
    )
    original = deepcopy(payload)

    ci.build_comparability_index(payload)

    assert payload == original
    capture = {
        "schema_version": ci.CAPTURE_SCHEMA_VERSION,
        "run_id": "wrong-run",
        "contract_revision": "revision",
        "candidate_reflection_payload": {
            **payload,
            "contract_revision": "revision",
        },
    }
    with pytest.raises(ci.ComparabilityIngestionError, match="run IDs"):
        ci.build_comparability_index(capture)
