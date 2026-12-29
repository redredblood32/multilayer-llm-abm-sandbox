"""Rendering, matching-plumbing and cache tests for the execution canvas view.

Streamlit session state is a plain patched dict; nothing here runs the app.
Matching equality is asserted against the production ``sim_loop_config``
helpers so the canvas can never grow an alternate matcher, and the locked
path is proven never to rebuild the committed execution plan.
"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_canvas_view as view
from simulation_engine.interface_designs import sim_loop_config as loop
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
)


def _content():
    return SimLoopContent(
        blocks=(
            SimLoopBlockContent("agent-1", "agent", ("agent-1",)),
            SimLoopBlockContent("cluster-1", "cluster", ("agent-2", "agent-3")),
            SimLoopBlockContent("generator-1", "generator", ()),
        ),
        agents=(
            SimLoopAgentContent("agent-1", (1,), "citizen"),
            SimLoopAgentContent("agent-2", (1,), "citizen"),
            SimLoopAgentContent("agent-3", (2,), "analyst"),
        ),
        lifecycle_colors=("blue", "red"),
        execution_options=("agent-1", "cluster-1", "generator-1"),
    )


def _condition(agent_type=None, layer=None, agent_ids=None, color=None):
    stage = {"action": "dock_and_send"}
    if layer is not None:
        stage["layer_id"] = layer
    if agent_type is not None:
        stage["agent_type"] = agent_type
    if agent_ids:
        stage["agent_ids"] = list(agent_ids)
    if color:
        stage["trigger_color"] = color
    return stage


def _generator(generator_id):
    return {"generator_id": generator_id, "action": "dock_and_send"}


def _flows():
    return [
        {"flow_id": "flow_0", "stages": [_condition(agent_type="citizen"), _condition(layer=2)]},
        {"flow_id": "flow_1", "stages": [_condition(agent_type="citizen"), _generator("generator-1")]},
    ]


ORDER = ["agent-1", "cluster-1", "generator-1"]


# --- native inputs -----------------------------------------------------------------


def test_draft_inputs_come_from_native_authoring_state_keys():
    session = {
        "sim_loop_ordered_tags": ["cluster-1", "ghost"],
        "conditional_execution_rows": [
            {"flow_id": "flow_0", "stage_index": 0, "agent_type": "citizen"},
            {"flow_id": "flow_0", "stage_index": 1, "layer_id": 2},
        ],
    }
    with patch.object(view.st, "session_state", session):
        order, flows = view.draft_canvas_inputs()
    assert order == ["cluster-1", "ghost"]
    assert flows[0]["flow_id"] == "flow_0"
    assert loop.normalize_conditional_execution_config({"flows": flows}) == {"flows": flows}


def test_locked_inputs_use_the_frozen_native_payload_not_draft_rows():
    session = {
        "sim_loop_ordered_tags": ["cluster-1"],
        "conditional_execution_rows": [
            {"flow_id": "flow_9", "stage_index": 0, "agent_type": "citizen"}
        ],
        "locked_conditional_execution": {
            "flows": [{"flow_id": "flow_0", "stages": [{"agent_type": "citizen"}]}]
        },
        "locked_execution_plan": [{"step_id": "cluster_cycle_0_cluster-1", "element_ids": ["agent-3", "agent-2"]}],
    }
    with patch.object(view.st, "session_state", session):
        order, flows = view.locked_canvas_inputs()
    assert order == ["cluster-1"]
    assert flows == [{"flow_id": "flow_0", "stages": [{"agent_type": "citizen", "action": "dock_and_send"}]}]


def test_locked_model_build_never_rebuilds_the_execution_plan():
    session = {
        "sim_loop_ordered_tags": ["wrong-draft"],
        "locked_execution_plan": [{"step_id": f"agent_cycle_{i}_{tag}"} for i,tag in enumerate(ORDER)],
        "locked_conditional_execution": {"flows": deepcopy(_flows())},
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("locked inspection must not rebuild the plan")

    with patch.object(view.st, "session_state", session), patch.object(
        loop, "build_execution_plan_from_tags", side_effect=forbidden
    ):
        model = view.cached_execution_model(_content(), *view.locked_canvas_inputs())
    assert model["order"] == ORDER
    assert [flow["flow_id"] for flow in model["raw_flows"]] == ["flow_0", "flow_1"]


# --- production matching plumbing ----------------------------------------------------


def test_stage_matches_come_from_the_production_helpers_with_member_ids():
    content = _content()
    flows = _flows()
    matches = view.compute_stage_matches(ORDER, flows, content)
    for flow in flows:
        flow_id = flow["flow_id"]
        for stage_index, stage in enumerate(loop._parsed_flow_stages(flow)):
            assert matches[(flow_id, stage_index)] == loop._sim_loop_stage_matches(
                ORDER, stage, content
            )
    # Cluster occurrences expose exactly the matching member Agent IDs.
    assert matches[("flow_0", 0)][1]["element_ids"] == ["agent-2"]
    assert matches[("flow_0", 1)][1]["element_ids"] == ["agent-3"]
    assert matches[("flow_1", 1)][2] == {"kind": "generator", "element_ids": ["generator-1"]}


def test_overlapping_flows_take_distinct_lanes_and_unmatched_flows_stay_visible():
    flows = _flows()
    flows.append(
        {"flow_id": "flow_2", "stages": [_condition(agent_type="ghost-type"), _condition(layer=7)]}
    )
    matches = view.compute_stage_matches(ORDER, flows, _content())
    lanes = view.lane_numbers(flows, matches)
    assert len(set(lanes.values())) == 3
    assert lanes["flow_2"] == 3


# --- session caches -------------------------------------------------------------------


def test_model_cache_is_keyed_by_signature_not_model_identity():
    session = {}
    calls = {"builds": 0}
    original = view.compute_execution_model

    def counting(content, order, flows, **kwargs):
        calls["builds"] += 1
        return original(content, order, flows, **kwargs)

    content = _content()
    flows = _flows()
    with patch.object(view.st, "session_state", session), patch.object(
        view, "compute_execution_model", side_effect=counting
    ):
        first = view.cached_execution_model(content, ORDER, flows)
        # A different, equal content object is the same signature: cache hit.
        second = view.cached_execution_model(_content(), list(ORDER), deepcopy(flows))
        assert first is second
        assert calls["builds"] == 1
        # Mutating the caller's flow list afterwards cannot poison the cache.
        flows[0]["stages"].append({"agent_type": "worker"})
        third = view.cached_execution_model(_content(), list(ORDER), deepcopy(_flows()))
        assert third is second
        assert calls["builds"] == 1
        # Genuinely new inputs miss and rebuild.
        view.cached_execution_model(content, ORDER[:2], _flows())
        assert calls["builds"] == 2


def test_model_cache_clears_when_the_content_signature_changes():
    session = {}
    content = _content()
    with patch.object(view.st, "session_state", session):
        base = view.cached_execution_model(content, ORDER, _flows())
        changed = view.cached_execution_model(
            content, ["cluster-1", "agent-1", "generator-1"], _flows()
        )
    assert base["revision"] != changed["revision"]


# --- figure ---------------------------------------------------------------------------


def _figure_model():
    return view.compute_execution_model(_content(), ORDER, _flows())


def test_figure_scales_every_dimension_with_zoom():
    model = _figure_model()
    full = view.build_execution_canvas_figure(model, zoom=1.0)
    half = view.build_execution_canvas_figure(model, zoom=0.5)
    assert full.layout.width == pytest.approx(model["width"], abs=1)
    assert half.layout.width == pytest.approx(model["width"] * 0.5, abs=1)
    assert tuple(full.layout.yaxis.range) == (
        full.layout.height,
        0,
    )
    assert full.layout.xaxis.fixedrange and full.layout.yaxis.fixedrange
    assert full.layout.dragmode == "pan"


def test_arrowheads_exist_only_for_regular_and_conditional_routes():
    model = _figure_model()
    figure = view.build_execution_canvas_figure(model, zoom=1.0)
    heads = [
        trace
        for trace in figure.data
        if getattr(trace, "meta", None) == {"role": "arrowhead"}
    ]
    solid_routes = [
        route for route in model["routes"] if route["kind"] in ("regular", "conditional")
    ]
    match_routes = [route for route in model["routes"] if route["kind"] == "match"]
    assert solid_routes
    assert match_routes
    assert len(heads) == len(solid_routes)
    lines = {
        round(float(trace.line.width), 2): getattr(trace, "meta", {}).get("role")
        for trace in figure.data
        if getattr(trace, "meta", {}).get("role") in ("regular", "conditional", "match")
    }
    assert any(width == pytest.approx(1.3) for width, role in lines.items() if role == "match")
    assert any(width == pytest.approx(2.6) for width, role in lines.items() if role != "match")


def test_hit_tiles_carry_occurrence_identity_not_row_indexes():
    model = _figure_model()
    figure = view.build_execution_canvas_figure(model, zoom=1.0)
    card_traces = [
        trace for trace in figure.data if getattr(trace, "meta", {}).get("role") == "card"
    ]
    assert len(card_traces) == len(model["cards"])
    assert sum(len(t.x) for t in card_traces) == len(model["hit_targets"])
    identities = {tuple(trace.customdata[0]) for trace in card_traces}
    expected = {tuple(hit["identity"]) for hit in model["hit_targets"]}
    assert identities == expected
    for trace in card_traces:
        kind, item, occurrence, revision, token = trace.customdata[0]
        assert revision == model["revision"] and token == model["token"]


def test_selected_card_is_highlighted_and_cards_are_never_dimmed():
    model = _figure_model()
    selected = (layout.FLOW, "flow_0", 0, model["revision"], model["token"])
    figure = view.build_execution_canvas_figure(model, zoom=1.0, selected=selected)
    rects = [shape for shape in figure.layout.shapes if shape.type == "rect"]
    assert any(
        shape.line.color == layout.SELECTED_COLOR and shape.fillcolor == layout.SELECTED_FILL
        for shape in rects
    )
    for shape in rects:
        # No unmatched-card dimming: uniform fill and no per-shape opacity.
        assert shape.fillcolor in (layout.CARD_FILL, layout.SELECTED_FILL)
        assert shape.opacity is None or shape.opacity == 1


def test_overview_scales_cards_and_text_to_ten_percent():
    model = _figure_model()
    floor = view.build_execution_canvas_figure(model, zoom=layout.MIN_ZOOM)
    sizes = [
        annotation.font.size
        for annotation in floor.layout.annotations
        if annotation.font and annotation.font.family and "Mono" in annotation.font.family
    ]
    assert sizes
    assert floor.layout.height == pytest.approx(model["height"] * 0.10, abs=1)
    assert min(sizes) == pytest.approx(layout.FONT * 0.10)


# --- selection and toolbar helpers ------------------------------------------------------


def test_selection_identity_from_event_validates_against_the_model():
    model = _figure_model()
    identity = (layout.BLOCK, "cluster-1", 1, model["revision"], model["token"])
    event = SimpleNamespace(selection=SimpleNamespace(points=[{"customdata": list(identity)}]))
    assert view.selection_identity_from_event(event, model) == identity
    stale = (layout.BLOCK, "cluster-1", 1, "0" * 16, model["token"])
    event = SimpleNamespace(selection=SimpleNamespace(points=[{"customdata": list(stale)}]))
    assert view.selection_identity_from_event(event, model) is None
    assert view.selection_identity_from_event(None, model) is None
    event = SimpleNamespace(selection=SimpleNamespace(points=[{"customdata": ("x",)}]))
    assert view.selection_identity_from_event(event, model) is None


def test_zoom_helpers_clamp_reset_and_fit():
    session = {}
    model = _figure_model()
    with patch.object(view.st, "session_state", session):
        session[view.ZOOM_KEY] = 1.0
        view._change_zoom(-1.0)
        assert session[view.ZOOM_KEY] == pytest.approx(layout.MIN_ZOOM, abs=1e-3)
        view._reset_zoom()
        assert session[view.ZOOM_KEY] == 1.0
        view._change_zoom(0.15)
        assert session[view.ZOOM_KEY] == pytest.approx(1.15)
        assert session[view.EPOCH_KEY] >= 1
        view._fit_canvas(model, expanded=False)
        fitted = session[view.ZOOM_KEY]
        assert layout.MIN_ZOOM - 0.001 <= fitted < 1.0
        assert session[view.SCROLL_RESET_KEY] >= 1


def test_fit_uses_the_measured_viewport_when_available():
    session = {view.PREFIX + "viewport_main": {"width": 4000, "height": 3000}}
    model = _figure_model()
    with patch.object(view.st, "session_state", session):
        view._fit_canvas(model, expanded=False)
    assert session[view.ZOOM_KEY] == 1.0


# --- all flow-type coverage through the full pipeline ------------------------------------


def test_full_pipeline_covers_all_combinations_long_flows_and_duplicates():
    content = _content()
    flows = [
        {"flow_id": "flow_0", "stages": [_condition(agent_type="citizen"), _condition(layer=2)]},
        {"flow_id": "flow_1", "stages": [_condition(agent_type="citizen"), _generator("generator-1")]},
        {"flow_id": "flow_2", "stages": [_generator("generator-1"), _condition(agent_type="citizen")]},
        {"flow_id": "flow_3", "stages": [_generator("generator-1"), _generator("generator-1")]},
        {
            "flow_id": "flow_4",
            "stages": [
                _generator("generator-1"),
                _condition(agent_type="citizen"),
                _condition(layer=2),
                _condition(agent_ids=["agent-2"], color="red"),
            ],
        },
    ]
    order = ["cluster-1", "generator-1", "cluster-1"]
    model = view.compute_execution_model(content, order, flows)
    kinds = {
        (route["source"][2], route["target"][1]) for route in model["routes"] if route["kind"] == "match"
    }
    for flow_id in ("flow_0", "flow_1", "flow_2", "flow_3", "flow_4"):
        stage_cards = [
            card for card in model["cards"]
            if card["key"][0] == layout.FLOW and card["key"][1] == flow_id
        ]
        assert stage_cards, flow_id
    # Both repeated cluster occurrences receive candidate links for stage one.
    stage_zero = sorted(
        route["source"][2] for route in model["routes"]
        if route["kind"] == "match" and route["target"] == ("flow", "flow_0", 0)
    )
    assert stage_zero == [0, 2]
    # The generator→generator flow matches only the exact generator tag,
    # at its single (middle) occurrence, for both stages.
    generator_links = sorted(
        route["source"][2] for route in model["routes"]
        if route["kind"] == "match" and route["target"][1] == "flow_3"
    )
    assert generator_links == [1, 1]
    # The final agent_ids+color stage reports its candidates by member ID.
    final_rows = model["stage_matches"][("flow_4", 3)]
    assert set(final_rows) == {0, 2}
    assert final_rows[0]["element_ids"] == ["agent-2"]
    assert kinds  # sanity


def test_generation_and_frozen_plan_invalidate_selection_and_cache():
    session={'active_simulation_project_id':'p','active_run_id':'r','sim_loop_locked':True,
             'locked_execution_plan':[{'step_id':'cluster_cycle_0_cluster-1','element_ids':['agent-3','agent-2']}]}
    with patch.object(view.st,'session_state',session):
        first=view.cached_execution_model(_content(),['cluster-1'],[])
        assert first['frozen_plan'][0]['element_ids']==['agent-3','agent-2']
        identity=(layout.BLOCK,'cluster-1',0,first['revision'],first['token'])
        session['active_run_id']='restored'
        second=view.cached_execution_model(_content(),['cluster-1'],[])
        assert not layout.valid_selection(second,identity)
        session['old_chart']={'selection':{'points':[{'customdata':identity}]}}
        view._on_chart_select('old_chart',first)
        assert view.SELECTION_KEY not in session
