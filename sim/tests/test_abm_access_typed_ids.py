from __future__ import annotations

import json

import pytest

from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime


class _Agent:
    element_type = "Agent"
    element_active = True
    narrative = ""
    push_inactive_snapshots = True

    def __init__(self, element_id: int | str) -> None:
        self.id = element_id
        self.ABM_snapshot = None

    def update_ABM_snapshot_to_json_task(self, snapshot):
        self.ABM_snapshot = snapshot
        return {"pushed": True}


def _owner(access_level=None, access_level_entries=None):
    integer_actor = _Agent(1)
    string_actor = _Agent("1")
    abm = runtime.ABM(
        grid_size=2,
        subgrid_size=1,
        cell_capacity=2,
        seed=1,
    )
    abm.load_elements([integer_actor, string_actor])
    abm.agent_positions = {1: (0, 0), "1": (0, 1)}
    abm.cell_occupancy[(0, 0)].append(1)
    abm.cell_occupancy[(0, 1)].append("1")

    owner = object.__new__(runtime.processor)
    owner.elements = {1: integer_actor, "1": string_actor}
    owner.abm = abm
    owner.abm_setup = {
        "access_level": {} if access_level is None else access_level,
        "access_level_entries": (
            [] if access_level_entries is None else access_level_entries
        ),
    }
    return owner, integer_actor, string_actor


def test_legacy_string_access_does_not_grant_integer_actor() -> None:
    owner, _integer_actor, _string_actor = _owner(access_level={"1": "abm"})

    owner._configure_abm_access_level()

    assert owner.abm.access_level["1"] == "abm"
    assert owner.abm.access_level[1] == {
        "scope": "dynamic_subgrid",
        "include_adjacent": False,
    }


def test_typed_access_entries_configure_both_textually_equal_ids() -> None:
    owner, _integer_actor, _string_actor = _owner(
        access_level_entries=[
            {"element_id": 1, "access": "abm"},
            {"element_id": "1", "access": {"scope": "none"}},
        ]
    )

    owner._configure_abm_access_level()

    assert owner.abm.access_level == {
        1: "abm",
        "1": {"scope": "none"},
    }


def test_typed_access_entries_survive_json_round_trip() -> None:
    entries = [
        {"element_id": 1, "access": "abm"},
        {"element_id": "1", "access": {"scope": "none"}},
    ]
    detached = json.loads(json.dumps(entries))
    owner, _integer_actor, _string_actor = _owner(
        access_level_entries=detached
    )

    owner._configure_abm_access_level()

    assert list(owner.abm.access_level) == [1, "1"]
    assert owner.abm.access_level[1] == "abm"
    assert owner.abm.access_level["1"] == {"scope": "none"}


@pytest.mark.parametrize(
    "entries,match",
    [
        ([{"element_id": 1}], "exactly element_id and access"),
        ([{"element_id": [], "access": "abm"}], "JSON-safe"),
        ([{"element_id": " ", "access": "abm"}], "JSON-safe"),
        (
            [
                {"element_id": 1, "access": "abm"},
                {"element_id": 1, "access": {"scope": "none"}},
            ],
            "Duplicate ABM access",
        ),
        (
            [{"element_id": 2, "access": "abm"}],
            "unknown typed element id",
        ),
    ],
)
def test_invalid_typed_access_entries_fail_fast(entries, match) -> None:
    owner, _integer_actor, _string_actor = _owner(
        access_level_entries=entries
    )

    with pytest.raises(ValueError, match=match):
        owner._configure_abm_access_level()


def test_mixed_legacy_and_typed_access_inputs_are_rejected() -> None:
    owner, _integer_actor, _string_actor = _owner(
        access_level={"1": "abm"},
        access_level_entries=[
            {"element_id": 1, "access": {"scope": "none"}}
        ],
    )

    with pytest.raises(ValueError, match="cannot both be non-empty"):
        owner._configure_abm_access_level()


def test_non_string_legacy_keys_are_rejected() -> None:
    owner, _integer_actor, _string_actor = _owner(access_level={1: "abm"})

    with pytest.raises(ValueError, match="use access_level_entries"):
        owner._configure_abm_access_level()


def test_invalid_generator_access_scope_is_rejected() -> None:
    owner, _integer_actor, _string_actor = _owner(
        access_level_entries=[
            {"element_id": "1", "access": "unlimited"},
        ]
    )
    owner.elements["1"].element_type = "Generator"

    with pytest.raises(ValueError, match="Invalid Generator ABM access scope"):
        owner._configure_abm_access_level()


def test_snapshot_push_grants_full_scope_only_to_intended_actor() -> None:
    owner, integer_actor, string_actor = _owner(
        access_level_entries=[
            {
                "element_id": 1,
                "access": {
                    "scope": "dynamic_subgrid",
                    "include_adjacent": False,
                },
            },
            {"element_id": "1", "access": "abm"},
        ]
    )
    owner._configure_abm_access_level()

    owner.abm.push_ABM_snapshots_to_elements(
        decision_point=1,
        tick=0,
    )

    assert integer_actor.ABM_snapshot["access_scope"] == "personal"
    assert string_actor.ABM_snapshot["access_scope"] == "full"
