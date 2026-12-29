"""An open Preview session upgrades its cached figure without resetting design."""
from copy import deepcopy
from unittest.mock import patch

from simulation_engine.interface_designs import abm_canvas_view as canvas
from simulation_engine.interface_designs import abm_workspace_view as view
from tests.test_abm_preview_integration import ready


def test_old_cached_figure_is_rebuilt_once_and_preserves_authoring(monkeypatch):
    monkeypatch.setattr(view, '_FIGURE_CACHE_REVISION', 1)
    app = ready()
    state = app.session_state
    cache_key, spec = deepcopy(state['preview_abm_figure_cache'])
    spec['layout'].pop('selectdirection', None)
    state['preview_abm_figure_cache'] = (cache_key, spec)
    preserved = {key: deepcopy(state[key]) for key in
                 ('decision_points', 'dp_colors', 'dp_is_saved', 'abm_spawn_design_locked')}

    monkeypatch.setattr(view, '_FIGURE_CACHE_REVISION', 2)
    with patch.object(canvas, 'build_grid_figure', wraps=canvas.build_grid_figure) as build:
        app.run()
        assert not app.exception
        assert build.call_count == 1
        assert state['preview_abm_figure_cache'][1]['layout']['selectdirection'] == 'd'
        assert {key: state[key] for key in preserved} == preserved
        app.run()
        assert not app.exception
        assert build.call_count == 1


def test_selection_change_overlays_outlines_without_rebuilding_the_figure():
    import json
    app = ready()
    state = app.session_state
    dp = state['decision_points'][0]['id']
    cached = deepcopy(state['preview_abm_figure_cache'])
    with patch.object(canvas, 'build_grid_figure', wraps=canvas.build_grid_figure) as build:
        for ids, box in (([1], False), ([0, 1], True), ([0, 1], True)):
            state['preview_abm_pending'] = dict(
                context='manual', context_token=view.event_token(state.filtered_state),
                dp_id=dp, selected_ids=ids, is_box=box, agent_id=None)
            app.run()
            assert not app.exception
            spec = json.loads(app.get('plotly_chart')[0].proto.spec)
            outlined = sorted((s['x0'], s['y0']) for s in spec['layout'].get('shapes', []))
            expected = canvas.selection_outline_shapes(8, 4, state[f'subgrid_multiselect_{dp}'])
            assert outlined == sorted((s['x0'], s['y0']) for s in expected)
        assert build.call_count == 0
    # Click [1] -> {1}; box [0,1] adds -> {0,1}; same box again removes both.
    assert state[f'subgrid_multiselect_{dp}'] == []
    assert state['preview_abm_figure_cache'] == cached
