"""Regression tests for Preview ABM drag-selection accuracy.

Root cause of the reported over-selection (mocks/integration/abm_drag_fix/
BROWSER_REPRO.md): Plotly's ``layout.selectdirection`` defaults to ``'any'``,
and the installed bundle (streamlit static ``PlotlyChart.CiTva_JK.js``,
``src/components/selections/select.js``) re-classifies any drag whose one side
is ``< min(0.6 * other side, MINSELECT=12px)`` into a full-plot band: a narrow
vertical drag inside tile 6 selected the whole second row (4,5,6,7) and a
narrow horizontal drag inside tile 0 selected the whole first column
(0,4,8,12). The tile-ID intersection parser was correct for the boxes it
received, so the fix pins ``selectdirection='d'`` on the figure layout: every
drag stays an exact rectangle. These tests lock that attribute plus the exact
payload geometry of both repro gestures and the preserved selection semantics.
"""
from __future__ import annotations

import pytest

from simulation_engine.interface_designs import abm_canvas_view as canvas

# Isolated review fixture geometry (dashboard_review_app.py): (20, 5).
GRID = 20
SUBGRID = 5
N = 4  # tiles per side; tile id = row * N + col


def _frontend_box(x0, x1, y0, y1):
    """Exact Streamlit frontend box shape: rect mapped to {xref, yref, x, y}."""
    return {
        "selection": {
            "points": [],
            "box": [{"xref": "x", "yref": "y", "x": [x0, x1], "y": [y0, y1]}],
        }
    }


def _ids(event):
    return canvas.selection_from_event(event, grid_size=GRID, subgrid_size=SUBGRID)


# --- the fix: figure layout pins diagonal (exact rectangle) selection --------


def test_box_mode_pins_selectdirection_to_exact_rectangles():
    figure = canvas.build_grid_figure(
        grid_size=GRID, subgrid_size=SUBGRID, colors={}, selection_mode="Box"
    )
    assert figure.layout.dragmode == "select"
    # The regression: without this attribute plotly defaults to 'any' and
    # expands narrow drags into full-plot row/column bands.
    assert figure.layout.selectdirection == "d"


def test_click_mode_keeps_toggle_surface_and_ignores_selectdirection():
    figure = canvas.build_grid_figure(
        grid_size=GRID, subgrid_size=SUBGRID, colors={}, selection_mode="Click"
    )
    assert figure.layout.dragmode in (False, "false")
    assert figure.layout.clickmode == "event+select"
    assert figure.layout.selectdirection == "d"  # inert without dragmode


def test_lasso_mode_keeps_lasso_and_pins_selectdirection():
    figure = canvas.build_grid_figure(
        grid_size=GRID, subgrid_size=SUBGRID, colors={}, selection_mode="Lasso"
    )
    assert figure.layout.dragmode == "lasso"
    assert figure.layout.selectdirection == "d"


# --- the two browser repro gestures, mapped into logical data coordinates ----


def test_narrow_vertical_drag_inside_tile_6_selects_only_tile_6():
    # BROWSER_REPRO: viewport (890,540)->(900,590), entirely inside tile 6
    # (row 1, col 2). The old 'any' mode selected the whole second row.
    event = _frontend_box(12.1, 12.4, 5.6, 7.1)
    assert _ids(event) == {"selected_ids": [6], "agent_id": None, "is_box": True}


def test_narrow_horizontal_drag_inside_tile_0_selects_only_tile_0():
    # BROWSER_REPRO second failure: (690,550)->(740,560) inside tile 0;
    # the old 'any' mode selected the whole first column (0,4,8,12).
    event = _frontend_box(0.3, 1.9, 0.4, 1.2)
    assert _ids(event) == {"selected_ids": [0], "agent_id": None, "is_box": True}


def test_reversed_narrow_drag_directions_collapse_to_same_tile():
    assert _ids(_frontend_box(12.4, 12.1, 7.1, 5.6))["selected_ids"] == [6]
    assert _ids(_frontend_box(1.9, 0.3, 1.2, 0.4))["selected_ids"] == [0]


def test_exact_tile_bounds_select_that_tile_alone():
    # Reversed y axis: small logical y is the visual top; exact edges exclude
    # neighbors via the parser epsilon.
    assert _ids(_frontend_box(10.0, 15.0, 5.0, 10.0))["selected_ids"] == [6]


def test_zero_area_box_selects_nothing():
    assert _ids(_frontend_box(12.0, 12.0, 5.0, 9.0))["selected_ids"] == []
    assert _ids(_frontend_box(12.0, 14.0, 6.0, 6.0))["selected_ids"] == []


# --- band payloads document the old failure mode, reported as sent -----------


def test_legacy_full_width_band_payload_still_maps_to_whole_row():
    # What the buggy 'any' classification delivered for the tile-6 drag.
    # The parser must stay faithful to whatever rect plotly emits (no silent
    # re-mapping); the fix constrains the drag itself via selectdirection='d'.
    band = _frontend_box(0.0, 20.0, 5.6, 7.1)
    assert set(_ids(band)["selected_ids"]) == {4, 5, 6, 7}


def test_intersection_semantics_preserved_for_grazed_neighbor():
    # 0.1 cell of overlap into tile 7 must still select it: box selection
    # remains additive intersection, not fully-contained tiles.
    assert set(_ids(_frontend_box(12.1, 15.1, 5.6, 7.1))["selected_ids"]) == {6, 7}


# --- points cannot widen a box, and agent hits ride along --------------------


def test_points_inside_box_payload_cannot_add_extra_tiles():
    event = _frontend_box(12.1, 12.4, 5.6, 7.1)
    event["selection"]["points"] = [
        # Cell-hit targets that a contaminated upstream selection could carry:
        # one from tile 6 and one from tile 9 (row 2, col 1).
        {"x": 12.5, "y": 5.5, "customdata": ["tile", "", "6"]},
        {"x": 7.5, "y": 12.5, "customdata": ["tile", "", "9"]},
    ]
    parsed = _ids(event)
    assert parsed["selected_ids"] == [6]
    assert parsed["is_box"] is True


def test_narrow_box_extracts_agent_hit_without_extending_tiles():
    event = _frontend_box(12.1, 12.4, 5.6, 7.1)
    event["selection"]["points"] = [
        {"x": 12.2, "y": 6.5, "customdata": ["agent", "A-3", "6"]},
    ]
    parsed = _ids(event)
    assert parsed["selected_ids"] == [6]
    assert parsed["agent_id"] == "A-3"


# --- accumulation through the real pending-event contract --------------------


def test_repro_gesture_accumulates_additively_into_manual_store():
    state = {"subgrid_multiselect_dp-a": [0, 5]}  # tiles selected before the drag
    event = dict(_ids(_frontend_box(12.1, 12.4, 5.6, 7.1)),
                 context="manual", context_token="t1", dp_id="dp-a")
    assert canvas.apply_canvas_event(
        state, event, context="manual", context_token="t1",
        dp_id="dp-a", total_subgrids=N * N,
    ) is True
    # The narrow drag inside tile 6 adds exactly 6 to the existing selection.
    assert state["subgrid_multiselect_dp-a"] == [0, 5, 6]


def test_stale_token_narrow_box_is_discarded():
    state = {"subgrid_multiselect_dp-a": [0, 5]}
    event = dict(_ids(_frontend_box(12.1, 12.4, 5.6, 7.1)),
                 context="manual", context_token="t0", dp_id="dp-a")
    assert canvas.apply_canvas_event(
        state, event, context="manual", context_token="t1",
        dp_id="dp-a", total_subgrids=N * N,
    ) is False
    assert state["subgrid_multiselect_dp-a"] == [0, 5]


@pytest.mark.parametrize("selection_mode", ["Click", "Box", "Lasso"])
def test_hit_target_surface_survives_in_every_mode(selection_mode):
    figure = canvas.build_grid_figure(
        grid_size=GRID, subgrid_size=SUBGRID, colors={}, selection_mode=selection_mode
    )
    hits = next(t for t in figure.data if t.name == "cell-hit-targets")
    assert len(hits.x) == GRID * GRID
    assert set(int(row[2]) for row in hits.customdata) == set(range(N * N))


def test_hit_targets_are_exact_cells_so_neighbours_never_tie():
    # Square markers sized for 440px overlapped when the column rendered the
    # chart narrower; Plotly then resolved a click to the down-right
    # neighbour. One-cell bars hit-test by containment instead.
    figure = canvas.build_grid_figure(grid_size=GRID, subgrid_size=SUBGRID, colors={})
    hits = next(t for t in figure.data if t.name == "cell-hit-targets")
    assert hits.type == "bar" and hits.width == 1
    for x, base, height, data in zip(hits.x, hits.base, hits.y, hits.customdata):
        col, row = int(x - .5), int(base)
        assert (x - .5, height) == (col, 1)
        assert int(data[2]) == (row // SUBGRID) * N + col // SUBGRID
    # Agents (size 11 -> Plotly inside-score 0.45) must beat a bar's minimum
    # inside-score (hoverdistance - 1.95) / 2.
    assert (figure.layout.hoverdistance - 1.95) / 2 > 1 - 3 / 5.5
