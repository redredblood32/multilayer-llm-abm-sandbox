"""Structured designs save and reopen through the artifact repository.

The earlier roundtrip tests stop at the ``simulation_loop`` mapping. This file
pushes that section through ``simulation_artifacts.ArtifactRepository`` (save
validates, load re-validates against the JSON schema), so a schema that
rejects the structure keys fails here.
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_execution_structures import WALK, base_state, walkthrough_state  # noqa: E402
from test_structure_export_roundtrip import NATIVE_KEYS, _reopen, _section  # noqa: E402

from simulation_artifacts import ArtifactRepository, ArtifactSnapshot
from simulation_artifacts import validation
from simulation_engine.interface_designs import execution_structures as xs

FIXTURE = Path(__file__).parent / "fixtures" / "minimal_design_snapshot.json"


def _roundtrip(tmp_path, section):
    base = json.loads(FIXTURE.read_text())
    base["simulation_loop"] = section
    snapshot = ArtifactSnapshot(**base)
    repo = ArtifactRepository(tmp_path)
    project = repo.create_project("structures")
    record = repo.save(snapshot, project_id=project.project_id, name="design")
    return repo.load(record.artifact_id).snapshot.simulation_loop


def test_flat_section_is_unchanged_through_the_repository(tmp_path):
    section = _section(base_state(["E1", "E2"]))
    loaded = _roundtrip(tmp_path, section)
    assert set(loaded) == set(NATIVE_KEYS) and loaded == section


def test_structured_draft_saves_and_reopens_through_the_repository(tmp_path):
    state = walkthrough_state()
    xs.switch_scope(state, "S2")
    state["sim_loop_draft_stages"] = [{"generator_id": "E5", "action": "dock_and_send"}]
    section = _section(state)
    loaded = _roundtrip(tmp_path, section)
    assert loaded == section
    reopened = _reopen(loaded)
    assert xs.active_scope(reopened) == "S2"
    for scope in xs.scope_ids(state):
        assert xs.scope_order(reopened, scope) == xs.scope_order(state, scope)
        assert xs.scope_flows(reopened, scope) == xs.scope_flows(state, scope)
    assert xs.design_issues(reopened, WALK) == []


def test_structured_lock_saves_and_reopens_exactly_through_the_repository(tmp_path):
    state = walkthrough_state()
    random.seed(3)
    xs.lock_design(state, WALK)
    section = _section(state)
    loaded = _roundtrip(tmp_path, section)
    assert loaded == section
    reopened = _reopen(loaded)
    assert xs.locked_step_0_fields(reopened) == xs.locked_step_0_fields(state)


def test_schema_without_structure_properties_rejects_structured_sections():
    """What a rolled-back revision does: refuse, never run the design flat."""
    schema = copy.deepcopy(validation.ARTIFACT_V1_SCHEMA)
    loop = schema["properties"]["simulation_loop"]["properties"]
    for key in ("structure_design", "locked_structures", "locked_structure_execution"):
        loop.pop(key)
    validator = validation.Draft202012Validator(schema)
    structured_loop = _section(walkthrough_state())
    errors = list(validator.iter_errors({"simulation_loop": structured_loop}))
    assert any("structure_design" in str(error.message) for error in errors)
    assert not any("structure_design" in str(e.message)
                   for e in validator.iter_errors({"simulation_loop": _section(base_state(["E1"]))}))


def test_recover_typed_ids_scoped_pushes_and_repeated_section_from_frozen_artifact(tmp_path):
    from simulation_engine.interface_designs import execution_canvas_view as canvas
    from simulation_engine.interface_designs.sim_loop_config import SimLoopBlockContent, SimLoopContent
    # These are runtime IDs. Widget labels deliberately use strings.
    content = SimLoopContent(tuple(SimLoopBlockContent(str(n), "generator", ()) for n in [7, 8, 9]),
                             (), (), ("7", "8", "9"))
    state = base_state([])
    state["agent_descriptors"] = {}
    state["generator_descriptors"] = {str(n): {"id": n} for n in (7, 8, 9)}
    xs.create_structure(state, -1)
    section_id = xs.section_of(state, "S1")["section_id"]
    xs.add_peer(state, section_id)
    for sid, n in [("S1", 7), ("S2", 8)]:
        xs.switch_scope(state, sid)
        xs.append_token(state, content, sid, str(n))
        xs.append_token(state, content, sid, xs.push_token(str(n)))
        xs.set_scope_rows(state, sid, [
            {"flow_id": "flow_0", "stage_index": index, "generator_id": element}
            for index, element in enumerate([str(n), "9"])
        ])
    xs.switch_scope(state, xs.OUTSIDE)
    xs.append_token(state, content, xs.OUTSIDE, "S1 ∥ S2")
    xs.set_scope_rows(state, xs.OUTSIDE, [
        {"flow_id": "flow_0", "stage_index": index, "generator_id": "9"} for index in range(2)])
    xs.lock_design(state, content)
    section = _section(state)
    del section["structure_design"]
    for definition in section["locked_structures"].values():
        definition["execution_plan"][1]["step_id"] = "shared_push"
    reopened = _reopen(_roundtrip(tmp_path, section))
    reopened.update(agent_descriptors={}, generator_descriptors=state["generator_descriptors"])
    assert xs.locked_step_0_fields(reopened)["run_config"]["conditional_execution"]["flows"][0]["stages"][0]["generator_id"] == 9

    def check_canvas(locked):
        plan = xs.plan_input(reopened, content, locked=locked)
        model = canvas.compute_structured_model(content, plan, signature="f" * 64)
        for sid, n in [("S1", 7), ("S2", 8)]:
            assert plan["steps"][sid]["abm_push:shared_push"]["element_ids"] == [n]
            if locked:
                assert plan["structures"][sid]["flows"][0]["stages"][0]["generator_id"] == n
            cards = [c for c in model["cards"] if c["owner"] == sid and c["key"][1] == "abm_push:shared_push"]
            assert len(cards) == 2
            assert all(any(str(n) in line["text"] for line in card["lines"]) for card in cards)
    check_canvas(True)
    xs.unlock_design(reopened)
    check_canvas(False)
    assert len(xs.sections(reopened)) == 1
    compiled = xs.lock_design(reopened, content)
    for sid, n in [("S1", 7), ("S2", 8)]:
        definition = compiled["structures"][sid]
        assert definition["element_ids"] == [n]
        assert [step["element_ids"] for step in definition["execution_plan"]] == [[n], [n]]
        assert [s["generator_id"] for s in definition["conditional_execution"]["flows"][0]["stages"]] == [n, 9]
    xs.unlock_design(reopened)
    xs.add_peer(reopened, xs.sections(reopened)[0]["section_id"])
    assert xs.scope_order(reopened, xs.OUTSIDE) == ["S1 ∥ S2 ∥ S3"] * 2
    assert len(xs.sections(reopened)) == 1
