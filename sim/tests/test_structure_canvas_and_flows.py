"""Scoped conditional flows, structured layout and inspection identities."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_execution_structures import MIXED, WALK, base_state, gen_flow, walkthrough_state  # noqa: E402

from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_canvas_view as canvas
from simulation_engine.interface_designs import execution_render_counters as counters
from simulation_engine.interface_designs import execution_structures as xs
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent, SimLoopBlockContent, SimLoopContent,
)


def mixed_state():
    state = base_state(["C1", "E1"])
    xs.create_structure(state, 1)
    xs.add_peer(state, xs.section_of(state, "S1")["section_id"])
    xs.append_token(state, MIXED, "S1", "A3")       # analyst
    xs.switch_scope(state, "S2")
    xs.append_token(state, MIXED, "S2", "A4")       # citizen
    xs.switch_scope(state, xs.OUTSIDE)
    return state


# Scoped conditional flows


def test_first_local_stage_targets_the_structure_later_stages_may_target_outside():
    state = walkthrough_state()
    assert xs.stage_target_options(state, "S2", 0) == ["S2"]
    assert xs.stage_target_options(state, "S2", 1) == ["S2", xs.OUTSIDE]
    assert xs.stage_target_options(state, xs.OUTSIDE, 3) == [xs.OUTSIDE]


def test_scope_content_offers_only_the_target_scopes_choices():
    state = walkthrough_state()
    s2 = xs.scope_content(state, WALK, "S2")
    assert [b.block_id for b in s2.blocks] == ["E5", "E6"]
    outside = xs.scope_content(state, WALK, xs.OUTSIDE)
    assert "E3" not in [b.block_id for b in outside.blocks]  # peer elements never offered


def test_outside_target_from_a_structure_compiles_to_explicit_ids():
    state = mixed_state()
    stage = {"agent_type": "citizen", "action": "dock_and_send"}
    compiled = xs.compile_stage_target(state, MIXED, "S2", xs.OUTSIDE, stage)
    # The runtime would reach S2's A4 as well; the stage names Outside's Agents.
    assert compiled["agent_ids"] == ["A1", "A2"]
    local = xs.compile_stage_target(state, MIXED, "S2", "S2", stage)
    assert local["agent_ids"] == ["A4"]


def test_empty_selection_cannot_widen_the_target():
    state = mixed_state()
    with pytest.raises(xs.StructureEditError, match="No Agents in S2"):
        xs.compile_stage_target(state, MIXED, "S2", "S2", {"agent_type": "analyst"})


def test_peer_agent_type_is_refused_at_commit():
    state = mixed_state()
    xs.assign_member  # S1 owns analyst A3; S2 may not select analyst through a predicate
    with pytest.raises(xs.StructureEditError):
        xs.compile_stage_target(state, MIXED, "S2", xs.OUTSIDE, {"agent_type": "analyst"})


@pytest.mark.parametrize("active", [True, False])
def test_peer_triggers_and_deliveries_are_rejected_even_for_inactive_peers(active):
    state = walkthrough_state()
    xs.set_initial_active(state, "S1", active)
    xs.set_scope_rows(state, "S2", gen_flow("flow_0", "E5", "E4"))
    issues = xs.design_issues(state, WALK)
    assert issues and "E4" in issues[0]
    xs.set_scope_rows(state, "S2", gen_flow("flow_0", "E3", "E6"))
    assert xs.design_issues(state, WALK)


def test_only_saved_flows_reach_step0_and_the_lock_notes_unfinished_drafts():
    state = walkthrough_state()
    xs.switch_scope(state, "S1")
    state["sim_loop_draft_stages"] = [{"generator_id": "E3", "action": "dock_and_send"}]
    xs.switch_scope(state, xs.OUTSIDE)
    xs.lock_design(state, WALK)
    flows = xs.locked_step_0_fields(state)["structures"]["S1"]["conditional_execution"]["flows"]
    assert [flow["flow_id"] for flow in flows] == ["flow_0"]
    assert "S1" in state[xs.LOCK_NOTE_KEY]


# Structured layout


def _model(state, content=WALK, locked=False):
    plan = xs.plan_input(state, content, locked=locked)
    return canvas.compute_structured_model(content, plan, signature="b" * 64), plan


def test_two_joins_and_s2_outside_stage_inside_s2_lane():
    model, _ = _model(walkthrough_state())
    bars = [route for route in model["routes"] if route["kind"] == "bar"]
    assert len([b for b in bars if b["source"][0] == "join"]) == 2
    assert len([b for b in bars if b["source"][0] == "entry"]) == 2
    s2 = next(f for f in model["frames"] if f["structure_id"] == "S2" and f["section_occurrence"] == 2)
    stage = next(c for c in model["cards"] if c["key"] == ("flow", "flow_0", 2, "S2", 2))
    assert s2["x0"] < stage["x0"] < stage["x1"] < s2["x1"] and s2["y0"] < stage["y0"] < s2["y1"]
    assert any("E1 · Outside" in line["text"] for line in stage["lines"])
    cross = [r for r in model["routes"] if r.get("cross_scope")]
    assert len(cross) == 1 and cross[0]["source"] == ("block", "E1", 0, "Outside", -1)


def test_join_sits_below_the_tallest_peer_and_outside_setup_follows_it():
    model, _ = _model(walkthrough_state())
    first = [f for f in model["frames"] if f["section_occurrence"] == 2]
    join = next(r for r in model["routes"] if r["source"] == ("join", 2))
    assert join["points"][0][1] > max(f["y1"] for f in first)
    assert len({f["y1"] for f in first}) == 2  # unequal heights
    setup = next(c for c in model["cards"] if c["key"][1] == "network_snapshot:outside_setup")
    assert setup["y0"] > join["points"][0][1]
    assert setup["lines"][0]["text"].endswith("Network snapshot")


def test_conditional_only_member_and_local_snapshot_push_render():
    model, _ = _model(walkthrough_state())
    s1_cards = [c for c in model["cards"] if c["key"][3] == "S1"]
    assert ("block", "abm_push:push_E3", 0, "S1", 2) in [c["key"] for c in s1_cards]
    assert not any(c["key"][0] == "block" and c["key"][1] == "E4" for c in s1_cards)
    assert any("E4" in line["text"] for c in s1_cards for line in c["lines"] if c["key"][0] == "flow")


def test_repeated_section_occurrences_get_distinct_frames_and_identities():
    state = walkthrough_state()
    order = xs.scope_order(state, xs.OUTSIDE)
    xs.set_scope_order(state, xs.OUTSIDE, [*order, "S1 ∥ S2"])
    model, _ = _model(state)
    occurrences = sorted({f["section_occurrence"] for f in model["frames"] if f["structure_id"] == "S1"})
    assert occurrences == [2, 5]
    first = [*("block", "E3", 1), model["revision"], model["token"], "S1", 2]
    second = [*("block", "E3", 1), model["revision"], model["token"], "S1", 5]
    assert layout.valid_selection(model, first) and layout.valid_selection(model, second)
    assert layout.selected_key(model, first) != layout.selected_key(model, second)


def test_empty_structure_frame_surrounds_header_and_precedes_join():
    state = base_state(["E1", "E2"])
    sid = xs.create_structure(state, 1)
    xs.assign_member(state, WALK, sid, "E3")
    model, _ = _model(state)
    frame, = model["frames"]
    lane, = [lane for lane in model["lanes"] if lane["owner"] == sid]
    header = [hit for hit in model["hit_targets"] if hit["identity"] == frame["header_identity"]]
    join = next(r for r in model["routes"] if r["source"][0] == "join")
    assert frame["y0"] < lane["title_y"] < lane["rule_y"] < frame["y1"]
    assert max(hit["y1"] for hit in header) <= frame["y1"]
    assert frame["y1"] < join["points"][0][1] < model["height"]


def test_every_repeated_visit_has_an_in_bounds_outside_candidate_route():
    state = walkthrough_state()
    order = xs.scope_order(state, xs.OUTSIDE)
    xs.set_scope_order(state, xs.OUTSIDE, order + ["S1 ∥ S2"] * 8)
    model, _ = _model(state)
    cards = {c["key"]: c for c in model["cards"]}
    cross = [r for r in model["routes"] if r.get("cross_scope")]
    assert len(cross) == 9
    assert len({r["points"][0] for r in cross}) == len(cross)
    for route in cross:
        source, target = cards[route["source"]], cards[route["target"]]
        first, last = route["points"][0], route["points"][-1]
        assert first[0] == source["x0"] and source["y0"] < first[1] < source["y1"]
        assert last[0] == target["x0"] and target["y0"] < last[1] < target["y1"]
        assert all(0 <= x <= model["width"] and 0 <= y <= model["height"] for x, y in route["points"])


def test_identical_flow_ids_across_scopes_resolve_to_their_own_scope():
    model, _ = _model(walkthrough_state())
    s1 = [model["revision"], model["token"], "S1", 2]
    s2 = [model["revision"], model["token"], "S2", 2]
    a = ["flow", "flow_0", 1, *s1]
    b = ["flow", "flow_0", 1, *s2]
    assert layout.valid_selection(model, a) and layout.valid_selection(model, b)
    assert model["scopes"]["S1"]["stage_specs"]["flow_0"][1]["generator_id"] == "E4"
    assert model["scopes"]["S2"]["stage_specs"]["flow_0"][1]["generator_id"] == "E6"
    assert not layout.valid_selection(model, ["flow", "flow_0", 2, *s1])


def test_long_ids_wrap_inside_cards_and_six_peers_render_side_by_side():
    ids = ["H1"] + [f"P{i}-with-a-deliberately-long-identifier-{i}" for i in range(1, 7)]
    content = SimLoopContent(blocks=tuple(SimLoopBlockContent(i, "generator", ()) for i in ids), agents=(),
                             lifecycle_colors=("red",), execution_options=tuple(ids))
    state = base_state(["H1"])
    first = xs.create_structure(state, 0)
    section = xs.section_of(state, first)["section_id"]
    for index in range(1, 7):
        sid = first if index == 1 else xs.add_peer(state, section)
        xs.append_token(state, content, sid, ids[index])
    model, _ = _model(state, content)
    frames = sorted(model["frames"], key=lambda f: f["x0"])
    assert len(frames) == 6 and len({f["y0"] for f in frames}) == 1
    assert all(a["x1"] < b["x0"] for a, b in zip(frames, frames[1:]))
    chars = (layout.CARD_WIDTH - 2 * layout.PAD) // (layout.FONT * 0.61)
    assert all(len(line["text"]) <= chars for c in model["cards"] for line in c["lines"])


def test_locked_plan_shows_frozen_members_per_occurrence():
    content = MIXED
    state = base_state(["C1", "C1"])
    xs.create_structure(state, 1)
    xs.append_token(state, content, "S1", "E2")
    xs.switch_scope(state, xs.OUTSIDE)
    import random
    random.seed(1)
    xs.lock_design(state, content)
    model, plan = _model(state, content, locked=True)
    frozen = plan["outside"]["frozen"]
    assert [c["key"] for c in model["cards"] if c["key"][1] == "C1"] == [
        ("block", "C1", 0, "Outside", -1), ("block", "C1", 1, "Outside", -1)]
    assert frozen[0]["element_ids"] != frozen[1]["element_ids"] or set(frozen[0]["element_ids"]) == {"A1", "A2"}


# Canvas cache key


def test_scope_switch_and_unfinished_values_do_not_rebuild_geometry(monkeypatch):
    state = walkthrough_state()
    monkeypatch.setattr(canvas.st, "session_state", state)
    counters.reset()
    first = canvas.cached_structured_model(WALK, xs.plan_input(state, WALK, locked=False))
    xs.switch_scope(state, "S2")
    state["sim_loop_draft_stages"] = [{"generator_id": "E5"}]
    state["sim_loop_agent_layer"] = 1
    state[canvas.ZOOM_KEY] = 0.7
    second = canvas.cached_structured_model(WALK, xs.plan_input(state, WALK, locked=False))
    assert second is first and counters.snapshot().get("geometry_builds") == 1
    xs.set_scope_rows(state, "S2", gen_flow("flow_0", "E5", "E6"))
    canvas.cached_structured_model(WALK, xs.plan_input(state, WALK, locked=False))
    assert counters.snapshot()["geometry_builds"] == 2
