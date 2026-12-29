"""Pure geometry/palette/event tests for the ABM Plotly canvas adapter.

These tests exercise only the pure module
``simulation_engine.interface_designs.abm_canvas_view`` — no Streamlit
runtime, no session caches, no spawn/spread algorithms.
"""
from __future__ import annotations

import math

import pytest

from simulation_engine.interface_designs import abm_canvas_view as canvas


class FakeSpec:
    """Duck-typed stand-in for ``spawn.SpawnLayerSpec``."""

    def __init__(self, layer_id, agent_ids, agent_types):
        self.layer_id = layer_id
        self.layer_key = f"key_{layer_id}"
        self.layer_label = f"Layer {layer_id}"
        self.agent_ids = tuple(agent_ids)
        self.agent_types = tuple(agent_types)


def _tile_customdata(subgrid_id):
    return [canvas.TILE_KIND, "", str(subgrid_id)]


def _agent_customdata(agent_id, subgrid_id):
    return [canvas.AGENT_KIND, agent_id, str(subgrid_id)]


# --- pure geometry -------------------------------------------------------------


def test_validate_geometry_returns_subgrids_per_side():
    assert canvas.validate_grid_geometry(12, 4) == 3
    assert canvas.validate_grid_geometry(10, 5) == 2


def test_validate_geometry_rejects_indivisible_pairs_like_10x4():
    with pytest.raises(ValueError):
        canvas.validate_grid_geometry(10, 4)


def test_validate_geometry_rejects_non_positive_sides():
    with pytest.raises(ValueError):
        canvas.validate_grid_geometry(0, 2)
    with pytest.raises(ValueError):
        canvas.validate_grid_geometry(8, -1)


# --- palette and stable type colors ----------------------------------------------


def test_production_five_color_palette_is_preserved():
    assert canvas.TILE_PALETTE == {
        "white": "#FFFFFF",
        "yellow": "#FFD700",
        "orange": "#FFA500",
        "red": "#FF4444",
        "blue": "#4488FF",
    }
    assert canvas.TILE_PALETTE_ORDER == (
        "white", "yellow", "orange", "red", "blue"
    )


def test_agent_type_colors_are_stable_distinct_and_not_layer_colors():
    first = canvas.agent_type_color("Firefighter")
    assert canvas.agent_type_color("Firefighter") == first
    assert canvas.agent_type_color(" Firefighter ") == first
    assert canvas.agent_type_color("FIREfighter") == first
    # Stable across the full production palette regardless of tile colors.
    assert first not in canvas.TILE_PALETTE.values()
    assert first in canvas.AGENT_TYPE_PALETTE
    assert canvas.agent_type_color("Resident") != canvas.agent_type_color("Firefighter")


# --- figure construction ----------------------------------------------------------


def _figure(figure):
    return figure


def test_figure_has_stable_fixed_size_and_fixed_axes():
    figure = canvas.build_grid_figure(
        grid_size=10, subgrid_size=2, colors={}
    )
    assert figure.layout.width == 460
    assert figure.layout.height == 460
    assert tuple(figure.layout.xaxis.range) == (0, 10)
    assert tuple(figure.layout.yaxis.range) == (10, 0)  # top-left logical row 0
    assert figure.layout.xaxis.fixedrange is True
    assert figure.layout.yaxis.fixedrange is True


def test_selection_mode_maps_to_dragmode_and_rejects_unknown():
    click = canvas.build_grid_figure(
        grid_size=10, subgrid_size=2, colors={}, selection_mode="Click"
    )
    box = canvas.build_grid_figure(
        grid_size=10, subgrid_size=2, colors={}, selection_mode="Box"
    )
    assert click.layout.dragmode in (False, "false")
    assert box.layout.dragmode == "select"
    # Exact-rectangle drags: plotly's 'any' default expands narrow drags into
    # full-plot row/column bands (mocks/integration/abm_drag_fix).
    assert box.layout.selectdirection == "d"
    with pytest.raises(ValueError):
        canvas.build_grid_figure(
            grid_size=10, subgrid_size=2, colors={}, selection_mode="Zoom"
        )


def test_tiles_render_as_one_batched_heatmap_not_shapes_per_cell():
    figure = canvas.build_grid_figure(
        grid_size=10, subgrid_size=2, colors={0: "red", 5: "blue"}
    )
    heatmaps = [
        trace for trace in figure.data if trace.type == "heatmap"
    ]
    assert len(heatmaps) == 1
    # 5x5 subgrids, top-left row 0 first in the z matrix.
    z = heatmaps[0].z
    assert len(z) == 5 and len(z[0]) == 5
    red = canvas.TILE_PALETTE_ORDER.index("red")
    blue = canvas.TILE_PALETTE_ORDER.index("blue")
    white = canvas.TILE_PALETTE_ORDER.index("white")
    assert z[0][0] == red
    assert z[1][0] == blue  # subgrid 5 -> row 1, col 0
    assert z[4][4] == white
    # No rect shapes for unselected tiles.
    assert figure.layout.shapes == () or len(figure.layout.shapes) == 0


@pytest.mark.parametrize("grid_size", [20, 18, 16, 15, 14, 12, 10, 9, 8])
def test_single_subgrid_color_covers_the_entire_grid(grid_size):
    colors = {0: "red"}
    figure = canvas.build_grid_figure(
        grid_size=grid_size,
        subgrid_size=grid_size,
        colors=colors,
        selected_subgrids=[0],
    )
    tiles = next(trace for trace in figure.data if trace.name == "tiles")
    # A single heatmap value needs both edges; one center leaves Plotly
    # inferring a one-cell-wide patch instead of the full subgrid.
    assert tuple(tiles.x) == (0, grid_size)
    assert tuple(tiles.y) == (0, grid_size)
    assert tuple(map(tuple, tiles.z)) == ((canvas.TILE_PALETTE_ORDER.index("red"),),)
    assert tiles.customdata[0][0] == [canvas.TILE_KIND, "", "0"]
    outline = figure.layout.shapes[0]
    assert (outline.x0, outline.x1, outline.y0, outline.y1) == (
        0, grid_size, 0, grid_size
    )
    assert colors == {0: "red"}


def test_selected_tiles_get_black_outlines_and_keep_fill():
    colors = {2: "yellow"}
    figure = canvas.build_grid_figure(
        grid_size=12, subgrid_size=4, colors=colors,
        selected_subgrids=[2, 8],
    )
    shapes = list(figure.layout.shapes)
    assert len(shapes) == 2
    # Subgrid 2 -> row 0, col 2 (top-left region).
    top_shape = shapes[0]
    assert top_shape["x0"] == 8 and top_shape["x1"] == 12
    assert top_shape["y0"] == 0 and top_shape["y1"] == 4
    assert top_shape["line"]["color"] == "#000000"
    # Colors dict was not mutated and fill preserved.
    assert colors == {2: "yellow"}


def test_cell_lattice_and_borders_are_batched_line_traces():
    figure = canvas.build_grid_figure(grid_size=8, subgrid_size=4, colors={})
    lines = [trace for trace in figure.data if trace.type == "scatter" and trace.mode == "lines"]
    assert len(lines) == 2
    border = next(
        trace for trace in lines
        if trace.line.color == canvas.ORDINARY_BORDER_COLOR
    )
    lattice = next(
        trace for trace in lines
        if trace.line.color == canvas.CELL_LATTICE_COLOR
    )
    assert border.line.width == canvas.ORDINARY_BORDER_WIDTH
    assert lattice.line.width == canvas.CELL_LATTICE_WIDTH
    assert len(border.x) == 18  # three vertical and three horizontal segments
    assert all((x is None) == (y is None) for x, y in zip(border.x, border.y))
    assert all(border.x[i] is None and border.y[i] is None for i in range(2,18,3))


def test_agent_overlay_uses_type_colors_with_customdata_and_deterministic_offsets():
    rows = (
        (1, "agent-b", 0, 0),
        (1, "agent-a", 0, 0),  # coincident cell -> deterministic radial offsets
        (2, "agent-c", 2, 1),
    )
    specs = (
        FakeSpec(1, ["agent-a", "agent-b"], ("Firefighter",)),
        FakeSpec(2, ["agent-c"], ("Resident",)),
    )
    figure = canvas.build_grid_figure(
        grid_size=12, subgrid_size=4, colors={},
        spawn_position_rows=rows, spawn_layer_specs=specs,
    )
    agent_traces = [
        trace for trace in figure.data
        if trace.type == "scatter" and trace.mode == "markers" and trace.name != "cell-hit-targets"
    ]
    assert {trace.name for trace in agent_traces} == {"Firefighter", "Resident"}
    firefighter = next(
        trace for trace in agent_traces if trace.name == "Firefighter"
    )
    assert firefighter.marker.color == canvas.agent_type_color("Firefighter")
    custom = {tuple(point) for point in firefighter.customdata}
    assert ("agent", "agent-a", "0") in custom
    assert ("agent", "agent-b", "0") in custom
    # Coincident agents received distinct deterministic display offsets.
    pairs = sorted(zip(firefighter.x, firefighter.y))
    assert pairs[0] != pairs[1]
    # Offsets stay near the cell center (0.5, 0.5) and are reproducible.
    again = canvas.build_grid_figure(
        grid_size=12, subgrid_size=4, colors={},
        spawn_position_rows=rows, spawn_layer_specs=specs,
    )
    firefighter_again = next(
        trace for trace in again.data
        if trace.type == "scatter" and trace.mode == "markers" and trace.name != "cell-hit-targets"
        and trace.name == "Firefighter"
    )
    assert sorted(zip(firefighter_again.x, firefighter_again.y)) == pairs
    for x, y in pairs:
        assert math.hypot(x - 0.5, y - 0.5) <= 0.32 + 1e-9
    # Stored position rows are never mutated.
    assert rows[0] == (1, "agent-b", 0, 0)


def test_agent_type_by_id_overrides_layer_inference():
    rows = ((1, "agent-a", 0, 0),)
    specs = (FakeSpec(1, ["agent-a"], ("Firefighter",)),)
    figure = canvas.build_grid_figure(
        grid_size=12, subgrid_size=4, colors={},
        spawn_position_rows=rows, spawn_layer_specs=specs,
        agent_type_by_id={"agent-a": "Resident"},
    )
    agent_traces = [
        trace for trace in figure.data
        if trace.type == "scatter" and trace.mode == "markers" and trace.name != "cell-hit-targets"
    ]
    assert [trace.name for trace in agent_traces] == ["Resident"]


def test_inspected_agent_is_emphasized_without_breaking_customdata():
    rows = ((1, "agent-a", 0, 0), (1, "agent-b", 3, 3))
    specs = (FakeSpec(1, ["agent-a", "agent-b"], ("Firefighter",)),)
    figure = canvas.build_grid_figure(
        grid_size=12, subgrid_size=4, colors={},
        spawn_position_rows=rows, spawn_layer_specs=specs,
        inspected_agent="agent-b",
    )
    emphasized = [
        trace for trace in figure.data
        if trace.type == "scatter" and trace.mode == "markers" and trace.name != "cell-hit-targets"
        and any("agent-b" in tuple(point) for point in (trace.customdata or []))
    ]
    assert len(emphasized) == 1
    assert emphasized[0].marker.size == 17
    assert emphasized[0].showlegend is False


def test_figure_is_pure_and_constructed_anew_each_call():
    colors = {0: "red"}
    selected = [0]
    first = canvas.build_grid_figure(
        grid_size=10, subgrid_size=5, colors=colors,
        selected_subgrids=selected,
    )
    second = canvas.build_grid_figure(
        grid_size=10, subgrid_size=5, colors=colors,
        selected_subgrids=selected,
    )
    assert first is not second
    assert first.to_dict() == second.to_dict()
    assert colors == {0: "red"}
    assert selected == [0]


# --- selection_from_event ---------------------------------------------------------


def test_selection_from_click_point_uses_customdata_not_trace_index():
    event = {
        "selection": {
            "points": [
                {"x": 1.0, "y": 1.0, "customdata": _tile_customdata(3)},
            ],
            "box": None,
        }
    }
    result = canvas.selection_from_event(event, grid_size=12, subgrid_size=4)
    assert result == {"selected_ids": [3], "agent_id": None, "is_box": False}


def test_coincident_tile_and_agent_hit_toggle_the_tile_once():
    event = [
        {"x": 1.0, "y": 1.0, "customdata": _tile_customdata(3)},
        {"x": 1.1, "y": 0.9, "customdata": _agent_customdata("agent-a", 3)},
    ]
    result = canvas.selection_from_event(event, grid_size=12, subgrid_size=4)
    assert result["selected_ids"] == [3]
    assert result["agent_id"] == "agent-a"
    assert result["is_box"] is False


def test_selection_falls_back_to_point_geometry_without_customdata():
    event = [{"x": 5.0, "y": 5.0}]
    result = canvas.selection_from_event(event, grid_size=12, subgrid_size=4)
    # Logical (5, 5), three tiles per side: row 1, col 1 -> subgrid 4.
    assert result["selected_ids"] == [4]


def test_box_selection_intersects_tiles_using_actual_bounds():
    n, sub = 5, 4
    box = {"x0": 1.0, "x1": 9.0, "y0": 1.0, "y1": 5.0}
    result = canvas.selection_from_event(
        {"selection": {"points": [], "box": box}},
        grid_size=n * sub, subgrid_size=sub,
    )
    # Rows 0-1, cols 0-2 -> row-major IDs.
    expected = {row * n + col for row in (0, 1) for col in (0, 1, 2)}
    assert set(result["selected_ids"]) == expected
    assert result["is_box"] is True


def test_box_selection_handles_dragged_direction_and_edges():
    # Same box dragged the other way, and exact boundary touch excluded.
    box = {"x0": 8.0, "x1": 0.0, "y0": 8.0, "y1": 0.0}
    result = canvas.selection_from_event(
        {"selection": {"points": [], "box": box}},
        grid_size=20, subgrid_size=4,
    )
    assert set(result["selected_ids"]) == {0, 1, 5, 6}
    edge = {"x0": 0.0, "x1": 4.0, "y0": 0.0, "y1": 4.0}
    edge_result = canvas.selection_from_event(
        {"selection": {"points": [], "box": edge}},
        grid_size=20, subgrid_size=4,
    )
    assert set(edge_result["selected_ids"]) == {0}


def test_empty_selection_returns_empty_ids():
    assert canvas.selection_from_event(
        {"selection": {"points": [], "box": None}},
        grid_size=12, subgrid_size=4,
    ) == {"selected_ids": [], "agent_id": None, "is_box": False}
    assert canvas.selection_from_event(
        {}, grid_size=12, subgrid_size=4
    )["selected_ids"] == []


def test_selection_helper_rejects_invalid_geometry():
    with pytest.raises(ValueError):
        canvas.selection_from_event(
            {"selection": {"points": [], "box": None}},
            grid_size=10, subgrid_size=4,
        )


# --- apply_canvas_event ------------------------------------------------------------


def test_manual_click_toggles_per_dp_store_independently():
    state = {}
    pending = lambda ids, dp: {
        "selected_ids": list(ids), "agent_id": None, "is_box": False,
        "context": "manual", "context_token": "t1", "dp_id": dp,
    }
    assert canvas.apply_canvas_event(
        state, pending([2], "dp-a"), context="manual", context_token="t1",
        dp_id="dp-a", total_subgrids=25,
    ) is True
    assert state["subgrid_multiselect_dp-a"] == [2]
    assert canvas.apply_canvas_event(
        state, pending([2], "dp-b"), context="manual", context_token="t1",
        dp_id="dp-b", total_subgrids=25,
    ) is True
    # Stores are independent per decision point.
    assert state["subgrid_multiselect_dp-a"] == [2]
    assert state["subgrid_multiselect_dp-b"] == [2]
    assert canvas.apply_canvas_event(
        state, pending([2], "dp-a"), context="manual", context_token="t1",
        dp_id="dp-a", total_subgrids=25,
    ) is True
    assert state["subgrid_multiselect_dp-a"] == []
    assert state["subgrid_multiselect_dp-b"] == [2]


def test_box_event_adds_unless_every_boxed_tile_is_already_selected():
    state = {"preview_abm_seed_selection": [1]}

    def box(ids):
        return canvas.apply_canvas_event(
            state, {"selected_ids": ids, "agent_id": None, "is_box": True,
                    "context": "seed", "context_token": "t1", "dp_id": None},
            context="seed", context_token="t1", dp_id=None, total_subgrids=25,
        )

    assert box([3, 4]) is True
    assert state["preview_abm_seed_selection"] == [1, 3, 4]
    # A box that also covers an unselected tile still only adds.
    assert box([4, 5]) is True
    assert state["preview_abm_seed_selection"] == [1, 3, 4, 5]
    # A box over tiles that are all selected removes exactly those tiles.
    assert box([3, 4]) is True
    assert state["preview_abm_seed_selection"] == [1, 5]
    # An empty or out-of-range box changes nothing.
    assert box([]) is False
    assert box([40]) is False
    assert state["preview_abm_seed_selection"] == [1, 5]


def test_stale_token_context_and_dp_events_are_discarded():
    state = {}
    base = {
        "selected_ids": [1], "agent_id": None, "is_box": False,
        "context": "manual", "context_token": "t1", "dp_id": "dp-a",
    }
    for mutated in (
        dict(base, context_token="t0"),
        dict(base, context="seed"),
        dict(base, dp_id="dp-b"),
    ):
        assert canvas.apply_canvas_event(
            state, mutated, context="manual", context_token="t1",
            dp_id="dp-a", total_subgrids=25,
        ) is False
    assert state == {}


def test_locked_events_update_inspector_only():
    state = {}
    pending = {
        "selected_ids": [1], "agent_id": "agent-a", "is_box": False,
        "context": "manual", "context_token": "t1", "dp_id": "dp-a",
    }
    assert canvas.apply_canvas_event(
        state, pending, context="manual", context_token="t1",
        dp_id="dp-a", total_subgrids=25, locked=True,
    ) is True
    assert state["preview_abm_inspected_agent"] == "agent-a"
    assert "subgrid_multiselect_dp-a" not in state


def test_result_and_inspection_contexts_never_edit_stores():
    for context in ("result", "inspection"):
        state = {}
        pending = {
            "selected_ids": [1], "agent_id": "agent-a", "is_box": False,
            "context": context, "context_token": "t1", "dp_id": None,
        }
        assert canvas.apply_canvas_event(
            state, pending, context=context, context_token="t1",
            dp_id=None, total_subgrids=25,
        ) is True  # inspector updated
        assert state == {"preview_abm_inspected_agent": "agent-a", "preview_abm_inspected_subgrid": 1}


def test_click_toggle_and_dedup_bounded_ids_only():
    state = {"subgrid_multiselect_dp": [1, 30]}  # 30 out of bounds, pruned
    pending = {
        "selected_ids": [1, 1, 40], "agent_id": None, "is_box": False,
        "context": "manual", "context_token": "t1", "dp_id": "dp",
    }
    assert canvas.apply_canvas_event(
        state, pending, context="manual", context_token="t1",
        dp_id="dp", total_subgrids=25,
    ) is True
    assert state["subgrid_multiselect_dp"] == []


def test_malformed_pending_event_is_discarded_without_changes():
    state = {}
    assert canvas.apply_canvas_event(
        state, "not-a-mapping", context="manual", context_token="t1",
        dp_id="dp", total_subgrids=25,
    ) is False
    assert canvas.apply_canvas_event(
        state,
        {"selected_ids": ["bad"], "agent_id": None, "is_box": False,
         "context": "manual", "context_token": "t1", "dp_id": "dp"},
        context="manual", context_token="t1",
        dp_id="dp", total_subgrids=25,
    ) is False
    assert state == {}


def test_total_subgrids_must_be_positive():
    with pytest.raises(ValueError):
        canvas.apply_canvas_event(
            {}, {"selected_ids": [], "agent_id": None, "is_box": False,
                 "context": "seed", "context_token": "t", "dp_id": None},
            context="seed", context_token="t", dp_id=None, total_subgrids=0,
        )


def test_actual_streamlit_box_payload_uses_bounds_without_cell_center_hits():
    event = {'selection': {'points': [], 'box': [{'xref':'x', 'yref':'y', 'x':[3.9,4.1], 'y':[0,1]}]}}
    parsed = canvas.selection_from_event(event, grid_size=8, subgrid_size=4)
    assert parsed == dict(selected_ids=[0,1], agent_id=None, is_box=True)


def test_every_cell_has_selectable_hit_target_and_every_tile_has_id():
    figure = canvas.build_grid_figure(grid_size=20, subgrid_size=5, colors={})
    hits = next(t for t in figure.data if t.name == 'cell-hit-targets')
    assert len(hits.x) == 400 and len(hits.customdata) == 400
    assert figure.layout.clickmode == 'event+select'
    labels = next(t for t in figure.data if t.name == 'subgrid-labels')
    assert not figure.layout.annotations
    assert list(labels.text) == [str(sid) for sid in range(16)]
    assert labels.hoverinfo == 'skip'
    assert set(int(row[2]) for row in labels.customdata) == set(range(16))
    assert set(int(row[2]) for row in hits.customdata) == set(range(16))


def test_selection_outlines_overlay_matches_a_full_build():
    base = canvas.build_grid_figure(grid_size=8, subgrid_size=4, colors={1: 'red'}).to_dict()
    full = canvas.build_grid_figure(grid_size=8, subgrid_size=4, colors={1: 'red'},
                                    selected_subgrids=[3, 0, 9]).to_dict()
    assert not base['layout'].get('shapes')
    assert canvas.selection_outline_shapes(8, 4, [3, 0, 9]) == full['layout']['shapes']
    assert [(s['x0'], s['y0']) for s in full['layout']['shapes']] == [(0, 0), (4, 4)]
    assert canvas.selection_outline_shapes(8, 4, ['bad']) == []


@pytest.mark.parametrize('grid,subgrid', __import__('simulation_engine.interface_designs.abm_grid_design_section',fromlist=['GRID_SUBGRID_PAIRS']).GRID_SUBGRID_PAIRS)
def test_every_production_geometry_retains_top_left_row_major_coordinates(grid,subgrid):
    if grid % subgrid:
        with pytest.raises(ValueError):canvas.validate_grid_geometry(grid,subgrid)
        return
    n=canvas.validate_grid_geometry(grid,subgrid)
    figure = canvas.build_grid_figure(grid_size=grid, subgrid_size=subgrid, colors={})
    tiles = next(trace for trace in figure.data if trace.name == 'tiles')
    # n values span n+1 exact boundaries, covering the full grid with no
    # gaps or overlaps for either singleton or multi-tile geometries.
    assert tuple(tiles.x) == tuple(range(0, grid + 1, subgrid))
    assert tuple(tiles.y) == tuple(range(0, grid + 1, subgrid))
    assert len(tiles.z) == n and all(len(row) == n for row in tiles.z)
    for row in range(n):
        for col in range(n):
            event=[{'x':col*subgrid+.5,'y':row*subgrid+.5}]
            assert canvas.selection_from_event(event,grid_size=grid,subgrid_size=subgrid)['selected_ids']==[row*n+col]


def test_color_catalog_resolves_collisions_and_is_independent_of_visible_layers():
    catalog={f'a{i}':f'type-{i}' for i in range(30)}
    colors=canvas.agent_type_colors(catalog.values())
    assert len(set(colors.values()))==len(catalog)
    rows=tuple((1,k,i%8,i//8) for i,k in enumerate(catalog))
    full=canvas.build_grid_figure(grid_size=8,subgrid_size=4,colors={},spawn_position_rows=rows,agent_type_by_id=catalog)
    one=canvas.build_grid_figure(grid_size=8,subgrid_size=4,colors={},spawn_position_rows=rows[:1],agent_type_by_id=catalog)
    extract=lambda f:{t.name:t.marker.color for t in f.data if t.type=='scatter' and t.mode=='markers' and t.name!='cell-hit-targets'}
    assert extract(one)['type-0']==extract(full)['type-0']
