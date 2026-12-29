"""Geometry, routing and selection-identity tests for the execution layout.

The layout module is pure: no Streamlit, no matching, no mock imports. These
tests feed production-shaped match results and assert shared card/text/bounds/
route/hit geometry, every-candidate visibility, crossing bridges, all two-stage
combinations, longer mixed flows and repeated-occurrence identities.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from simulation_engine.interface_designs import execution_canvas_layout as layout


def _content():
    blocks = (
        SimpleNamespace(block_id="agent-1", kind="agent", member_agent_ids=("agent-1",)),
        SimpleNamespace(
            block_id="cluster-1", kind="cluster", member_agent_ids=("agent-2", "agent-3")
        ),
        SimpleNamespace(block_id="generator-1", kind="generator", member_agent_ids=()),
    )
    agents = (
        SimpleNamespace(agent_id="agent-1", layer_ids=(1,), agent_type="citizen"),
        SimpleNamespace(agent_id="agent-2", layer_ids=(1,), agent_type="citizen"),
        SimpleNamespace(agent_id="agent-3", layer_ids=(2,), agent_type="analyst"),
    )
    return SimpleNamespace(
        blocks=blocks,
        agents=agents,
        lifecycle_colors=("red", "blue"),
        execution_options=("agent-1", "cluster-1", "generator-1"),
    )


def _agent(agent_id):
    return {"kind": "agent", "agent_type": agent_id}


def _gen(generator_id):
    return {"kind": "generator", "generator_id": generator_id}


def _agent_match(element_ids):
    return {"kind": "agent", "element_ids": list(element_ids)}


def _gen_match(generator_id):
    return {"kind": "generator", "element_ids": [generator_id]}


def _model(order, flow_specs, stage_matches, lanes, content=None):
    content = content or _content()
    flow_specs = list(flow_specs.items()) if isinstance(flow_specs, dict) else list(flow_specs)
    flows = [
        {"flow_id": flow_id, "stages": [dict(stage) for stage in stages]}
        for flow_id, stages in flow_specs
    ]
    meta = {
        flow_id: {"label": f"Flow {index + 1:02d}", "color": "#9b72ff"}
        for index, (flow_id, _) in enumerate(flow_specs)
    }
    signature = layout.content_signature(content, order, flows)
    return layout.build_canvas_model(
        ordered_tags=order,
        flows=flows,
        content=content,
        flow_stage_specs=dict(flow_specs),
        stage_matches=stage_matches,
        lane_by_flow=dict(lanes),
        flow_meta=meta,
        signature=signature,
    )


# --- signature ---------------------------------------------------------------------


def test_signature_tracks_every_content_component():
    content = _content()
    order = ["agent-1", "cluster-1"]
    flows = [{"flow_id": "flow_0", "stages": [_agent("citizen")]}]
    base = layout.content_signature(content, order, flows)
    assert base == layout.content_signature(_content(), list(order), [dict(flows[0])])
    changed = [
        layout.content_signature(content, ["cluster-1", "agent-1"], flows),
        layout.content_signature(content, order, []),
        layout.content_signature(
            content, order, [{"flow_id": "flow_1", "stages": [_agent("citizen")]}]
        ),
    ]
    variant_content = _content()
    variant_content.agents = (
        SimpleNamespace(agent_id="agent-1", layer_ids=(1,), agent_type="worker"),
        variant_content.agents[1],
        variant_content.agents[2],
    )
    changed.append(layout.content_signature(variant_content, order, flows))
    colors = _content()
    colors.lifecycle_colors = ("red",)
    changed.append(layout.content_signature(colors, order, flows))
    for signature in changed:
        assert signature != base
        assert len(signature) == 64


# --- geometry -----------------------------------------------------------------------


def test_dimensions_font_and_padding_contract():
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {"flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}]},
        {("flow_0", 0): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
         ("flow_0", 1): {1: _agent_match(["agent-3"])}},
        {"flow_0": 1},
    )
    assert layout.FONT in (13, 14)
    assert layout.PAD >= 16
    assert model["font_size"] == layout.FONT
    assert model["padding"] == layout.PAD
    assert model["width"] > layout.CARD_WIDTH
    assert model["height"] >= 300


def test_cards_never_overlap():
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {
            "flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}],
            "flow_1": [_gen("generator-1"), _gen("generator-1")],
        },
        {("flow_0", 0): {1: _agent_match(["agent-2", "agent-3"])},
         ("flow_1", 0): {2: _gen_match("generator-1")},
         ("flow_1", 1): {2: _gen_match("generator-1")}},
        {"flow_0": 1, "flow_1": 2},
    )
    cards = model["cards"]
    assert len(cards) == 3 + 2 + 2
    for index, first in enumerate(cards):
        for second in cards[index + 1:]:
            separated = (
                first["x0"] >= second["x1"]
                or second["x0"] >= first["x1"]
                or first["y0"] >= second["y1"]
                or second["y0"] >= first["y1"]
            )
            assert separated, (first["key"], second["key"])


def test_text_lines_sit_inside_card_padding():
    model = _model(
        ["cluster-1"],
        {},
        {},
        {},
    )
    for card in model["cards"]:
        for line in card["text"]:
            assert card["x0"] + layout.PAD - 0.5 <= line["x"] <= card["x1"] - layout.PAD + 0.5
            assert card["y0"] + layout.PAD / 2 <= line["y"] <= card["y1"] - layout.PAD / 2
        assert card["height"] == 2 * layout.PAD + layout.LINE * len(card["lines"])


def test_wrapped_long_text_grows_card_height():
    short = {"kind": "agent", "agent_ids": ["agent-1"]}
    long = {"kind": "agent", "agent_ids": [f"agent-{i:04d}" for i in range(30)]}
    sparse = _model([], {"f": [short]}, {}, {"f": 1})["cards"][0]
    dense = _model([], {"f": [long]}, {}, {"f": 1})["cards"][0]
    assert len(dense["lines"]) > len(sparse["lines"])
    assert dense["height"] > sparse["height"]


def test_all_stage_restrictions_appear_as_card_fields():
    stage = {
        "kind": "agent",
        "layer": 1,
        "agent_type": "citizen",
        "agent_ids": ["agent-1", "agent-2"],
        "color": "red",
    }
    model = _model(
        ["cluster-1"],
        {"flow_0": [stage, {"kind": "agent", "layer": 2}]},
        {("flow_0", 1): {0: _agent_match(["agent-3"])}},
        {"flow_0": 1},
    )
    stage_card = next(card for card in model["cards"] if card["key"] == ("flow", "flow_0", 0))
    text = " ".join(line["text"] for line in stage_card["lines"])
    assert "Layer: 1" in text
    assert "Agent type: citizen" in text
    assert "Agents: agent-1, agent-2" in text
    assert "Color is: red" in text
    assert "Action: Dock and send" in text


def test_candidate_summary_reports_none_without_matches():
    model = _model(
        ["cluster-1"],
        {"flow_0": [_gen("generator-1"), {"kind": "agent", "layer": 2}]},
        {},
        {"flow_0": 1},
    )
    stage_card = next(card for card in model["cards"] if card["key"] == ("flow", "flow_0", 0))
    text = " ".join(line["text"] for line in stage_card["lines"])
    assert "Matching order steps: None" in text


# --- occurrences and flows -----------------------------------------------------------


def test_repeated_occurrences_have_unique_identities_and_links():
    order = ["cluster-1", "generator-1", "cluster-1"]
    model = _model(
        order,
        {"flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}]},
        {("flow_0", 0): {0: _agent_match(["agent-2", "agent-3"]),
                         2: _agent_match(["agent-2", "agent-3"])},
         ("flow_0", 1): {0: _agent_match(["agent-3"]),
                         2: _agent_match(["agent-3"])}},
        {"flow_0": 1},
    )
    block_keys = [card["key"] for card in model["cards"] if card["key"][0] == layout.BLOCK]
    assert ("block", "cluster-1", 0) in block_keys
    assert ("block", "cluster-1", 2) in block_keys
    assert len(set(block_keys)) == len(block_keys)
    identities = {tuple(hit["identity"][:3]) for hit in model["hit_targets"]}
    assert ("block", "cluster-1", 0) in identities
    assert ("block", "cluster-1", 2) in identities
    stage_zero_links = [
        route for route in model["routes"]
        if route["kind"] == "match" and route["target"] == ("flow", "flow_0", 0)
    ]
    assert sorted(route["source"][2] for route in stage_zero_links) == [0, 2]


def test_all_four_two_stage_combinations_route():
    order = ["agent-1", "cluster-1", "generator-1"]
    combos = {
        "flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}],
        "flow_1": [_agent("citizen"), _gen("generator-1")],
        "flow_2": [_gen("generator-1"), _agent("citizen")],
        "flow_3": [_gen("generator-1"), _gen("generator-1")],
    }
    matches = {
        ("flow_0", 0): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
        ("flow_0", 1): {1: _agent_match(["agent-3"])},
        ("flow_1", 0): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
        ("flow_1", 1): {2: _gen_match("generator-1")},
        ("flow_2", 0): {2: _gen_match("generator-1")},
        ("flow_2", 1): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
        ("flow_3", 0): {2: _gen_match("generator-1")},
        ("flow_3", 1): {2: _gen_match("generator-1")},
    }
    lanes = {flow_id: index + 1 for index, flow_id in enumerate(combos)}
    model = _model(order, combos, matches, lanes)
    assert len(model["lanes"]) == 5
    for flow_id, expected in (
        ("flow_0", 3),
        ("flow_1", 3),
        ("flow_2", 3),
        ("flow_3", 2),
    ):
        links = [
            route for route in model["routes"]
            if route["kind"] == "match" and route["target"][1] == flow_id
        ]
        assert len(links) == expected, flow_id
        stage_cards = [
            card for card in model["cards"]
            if card["key"][0] == layout.FLOW and card["key"][1] == flow_id
        ]
        assert [card["row"] for card in stage_cards] == [0, 1]
    conditional = [route for route in model["routes"] if route["kind"] == "conditional"]
    assert len(conditional) == 4
    assert all(route["color"] == "#9b72ff" for route in conditional)


def test_long_mixed_flow_links_every_stage():
    stages = [
        _gen("generator-1"),
        _agent("citizen"),
        {"kind": "agent", "layer": 2},
        _gen("generator-1"),
    ]
    matches = {
        ("flow_9", 0): {2: _gen_match("generator-1")},
        ("flow_9", 1): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
        ("flow_9", 2): {1: _agent_match(["agent-3"])},
        ("flow_9", 3): {2: _gen_match("generator-1")},
    }
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {"flow_9": stages},
        matches,
        {"flow_9": 1},
    )
    stage_cards = [
        card for card in model["cards"]
        if card["key"][0] == layout.FLOW and card["key"][1] == "flow_9"
    ]
    assert [card["row"] for card in stage_cards] == [0, 1, 2, 3]
    for stage_index in range(4):
        links = [
            route for route in model["routes"]
            if route["kind"] == "match" and route["target"] == ("flow", "flow_9", stage_index)
        ]
        assert links, stage_index
    assert len([r for r in model["routes"] if r["kind"] == "conditional"]) == 3


def test_generator_matches_are_exact_tag_occurrences():
    model = _model(
        ["generator-1", "cluster-1", "generator-1"],
        {"flow_0": [_gen("generator-1"), _gen("generator-1")]},
        {("flow_0", 0): {0: _gen_match("generator-1"), 2: _gen_match("generator-1")},
         ("flow_0", 1): {0: _gen_match("generator-1"), 2: _gen_match("generator-1")}},
        {"flow_0": 1},
    )
    for stage_index in (0, 1):
        links = [
            route for route in model["routes"]
            if route["kind"] == "match" and route["target"] == ("flow", "flow_0", stage_index)
        ]
        assert sorted(route["source"][2] for route in links) == [0, 2]
        for route in links:
            assert route["source"][1] == "generator-1"


def test_overlapping_flows_keep_separate_lanes_without_overlap():
    order = ["agent-1", "cluster-1", "generator-1"]
    combos = {
        "flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}],
        "flow_1": [_agent("citizen"), _gen("generator-1")],
        "flow_2": [_gen("generator-1"), _agent("citizen")],
    }
    matches = {
        ("flow_0", 0): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
        ("flow_0", 1): {1: _agent_match(["agent-3"])},
        ("flow_1", 0): {0: _agent_match(["agent-1"])},
        ("flow_1", 1): {2: _gen_match("generator-1")},
        ("flow_2", 0): {2: _gen_match("generator-1")},
        ("flow_2", 1): {1: _agent_match(["agent-2"])},
    }
    lanes = {flow_id: index + 1 for index, flow_id in enumerate(combos)}
    model = _model(order, combos, matches, lanes)
    flow_lanes = {card["lane"] for card in model["cards"] if card["key"][0] == layout.FLOW}
    assert flow_lanes == {1, 2, 3}
    for index, first in enumerate(model["cards"]):
        for second in model["cards"][index + 1:]:
            assert (
                first["x0"] >= second["x1"]
                or second["x0"] >= first["x1"]
                or first["y0"] >= second["y1"]
                or second["y0"] >= first["y1"]
            )


def test_lane_numbers_must_be_unique_and_positive():
    with pytest.raises(ValueError):
        _model_with_flows(["flow_0", "flow_1"], {"flow_0": 1, "flow_1": 1})
    with pytest.raises(ValueError):
        _model_with_flows(["flow_0", "flow_1"], {"flow_0": 1, "flow_1": 0})


def _model_with_flows(flow_ids, lanes):
    specs = {flow_id: [_agent("citizen"), {"kind": "agent", "layer": 2}] for flow_id in flow_ids}
    return _model(["agent-1"], specs, {}, {flow_id: lanes[flow_id] for flow_id in flow_ids})


# --- routes -------------------------------------------------------------------------


def test_regular_lane_draws_solid_arrows_between_consecutive_blocks():
    model = _model(["agent-1", "cluster-1", "generator-1"], {}, {}, {})
    regular = [route for route in model["routes"] if route["kind"] == "regular"]
    assert len(regular) == 2
    for route in regular:
        (start, end) = route["points"]
        assert start[0] == end[0]
        assert end[1] > start[1]  # screen coordinates grow downward
    assert model["routes"][0]["color"] == layout.REGULAR_COLOR


def test_match_links_are_thin_gutter_routes_without_stops_inside_cards():
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {"flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}]},
        {("flow_0", 0): {0: _agent_match(["agent-1"]), 1: _agent_match(["agent-2"])},
         ("flow_0", 1): {1: _agent_match(["agent-3"])}},
        {"flow_0": 1},
    )
    match_routes = [route for route in model["routes"] if route["kind"] == "match"]
    assert len(match_routes) == 3
    for route in match_routes:
        assert len(route["points"]) == 6
        source = route["points"][0]
        band_start, band_end = route["points"][2], route["points"][3]
        assert band_start[1] == band_end[1]
        assert band_start[0] != band_end[0]
        assert source[0] == model["cards"][0]["x1"] or source[0] > model["lanes"][0]["x"]
    # Source tracks live in the first gutter and never collide.
    source_tracks = sorted(route["points"][1][0] for route in match_routes)
    assert len(set(source_tracks)) == len(source_tracks)


def test_band_routes_stay_below_their_row_cards():
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {"flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}]},
        {("flow_0", 0): {1: _agent_match(["agent-2"])},
         ("flow_0", 1): {1: _agent_match(["agent-3"])}},
        {"flow_0": 1},
    )
    assert model["routes"]
    for route in model["routes"]:
        if route["kind"] != "match":
            continue
        band_y = route["points"][2][1]
        band = next(
            edge["band"] for edge in model["edges"]
            if edge["source"] == route["source"] and edge["target"] == route["target"]
        )
        expected_bottom = max(
            card["y1"] for card in model["cards"] if card["row"] == band
        )
        assert band_y > expected_bottom


def test_crossing_horizontal_segments_bridge_with_gaps():
    stages_long = [
        _gen("generator-1"),
        _gen("generator-1"),
        _gen("generator-1"),
        _gen("generator-1"),
    ]
    matches = {
        ("flow_long", 3): {0: _gen_match("generator-1")},
        ("flow_short", 0): {2: _gen_match("generator-1")},
    }
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {"flow_short": [_gen("generator-1")], "flow_long": stages_long},
        matches,
        {"flow_short": 1, "flow_long": 2},
    )
    crossings = model["crossings"]
    assert crossings, "expected at least one bridged crossing"
    for route in model["routes"]:
        if route["kind"] != "match":
            continue
        for (ax, ay), (bx, by) in route["segments"]:
            assert ax == bx or ay == by
            if ay != by:  # bridges interrupt horizontal segments only
                continue
            low, high = sorted((ax, bx))
            for crossing_x, crossing_y in crossings:
                if abs(crossing_y - ay) < 0.5:
                    assert not (low + 0.5 < crossing_x < high - 0.5)


# --- hit targets and selection identity -----------------------------------------------


def test_hit_targets_tile_the_whole_card():
    model = _model(
        ["agent-1", "cluster-1", "generator-1"],
        {"flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}]},
        {("flow_0", 0): {1: _agent_match(["agent-2"])}, ("flow_0", 1): {1: _agent_match(["agent-3"])}},
        {"flow_0": 1},
    )
    for card in model["cards"]:
        identity = [card["key"][0], card["key"][1], card["key"][2]]
        tiles = [
            hit for hit in model["hit_targets"]
            if hit["identity"][:3] == identity
        ]
        columns = -(-card["width"] // 30)
        rows = -(-card["height"] // 30)
        assert len(tiles) == columns * rows
        assert min(hit["x0"] for hit in tiles) == pytest.approx(card["x0"])
        assert max(hit["x1"] for hit in tiles) == pytest.approx(card["x1"])
        assert min(hit["y0"] for hit in tiles) == pytest.approx(card["y0"])
        assert max(hit["y1"] for hit in tiles) == pytest.approx(card["y1"])


def test_valid_selection_requires_revision_and_occurrence_identity():
    order = ["agent-1", "cluster-1", "generator-1"]
    model = _model(
        order,
        {"flow_0": [_agent("citizen"), {"kind": "agent", "layer": 2}]},
        {("flow_0", 0): {0: _agent_match(["agent-1"])}},
        {"flow_0": 1},
    )
    good_block = (layout.BLOCK, "cluster-1", 1, model["revision"], model["token"])
    good_stage = (layout.FLOW, "flow_0", 0, model["revision"], model["token"])
    assert layout.valid_selection(model, good_block)
    assert layout.valid_selection(model, good_stage)
    assert layout.selected_key(model, good_stage) == (layout.FLOW, "flow_0", 0)
    stale = (layout.BLOCK, "cluster-1", 1, "0" * 16, model["token"])
    retokened = (layout.BLOCK, "cluster-1", 1, model["revision"], "0" * 16)
    missing = (layout.BLOCK, "cluster-1", 3, model["revision"], model["token"])
    drifted = (layout.BLOCK, "generator-1", 1, model["revision"], model["token"])
    out_of_flow = (layout.FLOW, "flow_0", 2, model["revision"], model["token"])
    wrong_kind = ("lane", "cluster-1", 1, model["revision"], model["token"])
    not_int = (layout.BLOCK, "cluster-1", "1", model["revision"], model["token"])
    short = (layout.BLOCK, "cluster-1", 1, model["revision"])
    for invalid in (stale, retokened, missing, drifted, out_of_flow, wrong_kind, not_int, short, None, "x"):
        assert not layout.valid_selection(model, invalid)
    other = _model(order, {}, {}, {})
    assert not layout.valid_selection(other, good_block)


def test_empty_order_and_flows_produce_a_minimal_model():
    model = _model([], {}, {}, {})
    assert model["cards"] == []
    assert model["routes"] == []
    assert model["height"] >= 300
    assert not layout.valid_selection(model, (layout.BLOCK, "x", 0, model["revision"], model["token"]))


def test_unknown_tag_renders_as_a_card_without_members():
    model = _model(["ghost"], {}, {}, {})
    card = model["cards"][0]
    assert card["key"] == (layout.BLOCK, "ghost", 0)
    assert card["kind"] == "unknown"
    text = " ".join(line["text"] for line in card["lines"])
    assert "Unknown execution tag" in text
