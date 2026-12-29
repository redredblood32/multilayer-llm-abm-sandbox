"""Spawn & Color column refinements: mounted regressions over the real fragment.

The shared harness (``fixtures/abm_preview_harness.py``, reused through
``test_abm_preview_integration``) mounts the real ``render_abm_workspace``
fragment with stub navigation only. Tests assert the Spawn & Color column split
behaviorally (which controls mount where, canonical state propagation), that
the Parameters stage keeps its inspector without duplicate PNG media, and that the
Spawn & Color stage — including its spread RESULT context — mounts neither
media expander nor performs any GIF-building work.
"""
from copy import deepcopy
from unittest.mock import patch

from tests.fragment_app_test import FragmentAppTest
from tests.test_abm_preview_integration import HARNESS, button, ready
from simulation_engine.interface_designs import abm_workspace_view as view


def _column_with_subheader(app, value):
    return next(column for column in app.get('column')
                if any(h.value == value for h in column.subheader))


def test_spawn_and_color_blocks_split_by_column_ancestry():
    # The unlocked Spawn Design block presents its own lock in the left column.
    draft = FragmentAppTest.from_file(HARNESS, default_timeout=40).run()
    assert not draft.exception
    button(draft, 'Lock grid size').click().run(); assert not draft.exception
    draft.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
    assert not draft.exception
    draft_left = _column_with_subheader(draft, 'Spawn Design')
    assert any(r.key == 'preview_abm_stage' for r in draft_left.radio)
    assert 'abm_spawn_lock_btn' in {b.key for b in draft_left.button}
    # ready() continues through Save/Lock Spawn, so the left column then shows
    # the native locked action — the Spawn unlock — in the same column.
    app = ready()
    left = _column_with_subheader(app, 'Spawn Design')
    middle = next(column for column in app.get('column')
                  if any(r.key == 'preview_abm_selection_mode' for r in column.radio))
    right = _column_with_subheader(app, 'Color Design')
    assert 'abm_spawn_unlock_btn' in {b.key for b in left.button}
    assert 'abm_spawn_lock_btn' not in {b.key for b in left.button}
    assert any(b.label.strip() == 'Save Layer Spawn' for b in left.button)
    assert any(n.key == 'abm_spawn_seed' for n in left.number_input)
    # Middle: only the interactive canvas.
    assert len(middle.get('plotly_chart')) == 1
    assert not [b for b in middle.button]
    # Right: the complete Color Design block including the ABM lock decision,
    # and never any Spawn Design control.
    assert any(r.key == 'preview_abm_dp_id' for r in right.radio)
    assert {'Apply Color', 'Save DP grid',
            'Lock ABM Design'} <= {b.label.strip() for b in right.button}
    assert not any(b.label == 'Clear selection' for b in app.button)
    assert not any('agents positioned' in c.value for c in app.caption)
    assert not any('agents positioned' in m.value for m in app.markdown)
    assert not [b for b in right.button if b.key == 'abm_spawn_lock_btn']
    assert 'abm_spawn_unlock_btn' not in {b.key for b in right.button}
    assert {b.key for b in left.button if b.key}.isdisjoint(
        {b.key for b in right.button if b.key})


def test_inspector_survives_outside_spawn_and_color_without_duplicate_png():
    app = ready()
    app.radio(key='preview_abm_stage').set_value('Parameters').run()
    assert not app.exception
    assert any(h.value == 'Grid inspector' for h in app.subheader)
    assert not any(e.label == 'Production PNG preview' for e in app.expander)
    assert len(app.get('plotly_chart')) == 1
    # Locating an Agent still shows its inspection table, without the removed
    # subgrid heading, colour caption or occupancy summary.
    positions = deepcopy(app.session_state['abm_spawn_initial_positions'])
    app.selectbox(key='preview_abm_locate').set_value('a').run()
    assert not app.exception
    assert any('a' in table.value['Agent'].tolist() for table in app.dataframe
               if 'Agent' in table.value.columns)
    assert not any(m.value.startswith('**Subgrid ') for m in app.markdown)
    assert not any(c.value.startswith('Color · ') or 'busiest cell' in c.value
                   for c in app.caption)
    assert app.session_state['abm_spawn_initial_positions'] == positions
    app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
    assert not app.exception
    assert not any(h.value == 'Grid inspector' for h in app.subheader)
    assert not any(e.label == 'Production PNG preview' for e in app.expander)
    assert len(app.get('plotly_chart')) == 1
    app.radio(key='preview_abm_stage').set_value('Parameters').run()
    assert not app.exception
    assert any(h.value == 'Grid inspector' for h in app.subheader)
    assert not any(e.label == 'Production PNG preview' for e in app.expander)
    assert len(app.get('plotly_chart')) == 1


def test_manual_selection_apply_and_save_propagate_from_the_right_column():
    app = ready()
    s = app.session_state
    dp = s['decision_points'][0]['id']
    right = _column_with_subheader(app, 'Color Design')
    assert dp in {str(r.value) for r in right.radio}
    # Canvas box selection stages into the canonical selection key.
    s['preview_abm_pending'] = dict(context='manual',
        context_token=view.event_token(s.filtered_state), dp_id=dp,
        selected_ids=[0, 1], is_box=True, agent_id=None)
    app.run(); assert not app.exception
    assert s[f'subgrid_multiselect_{dp}'] == [0, 1]
    app.selectbox(key=f'color_select_{dp}').set_value('red').run()
    button(app, 'Apply Color').click().run(); assert not app.exception
    assert s['dp_colors'][dp][0] == 'red' and s['dp_colors'][dp][1] == 'red'
    assert s[f'subgrid_multiselect_{dp}'] == []
    assert s['dp_is_saved'][dp] is False
    # Preview completeness gate: unsaved points block the ABM lock.
    assert button(app, 'Lock ABM Design').disabled
    assert not any(c.value == view._UNSAVED_DP_GRID_ISSUE for c in app.caption)
    button(app, 'Save DP grid').click().run(); assert not app.exception
    assert s['dp_is_saved'][dp] is True
    assert not app.button(key='lock_abm_design_btn').disabled
    app.button(key='lock_abm_design_btn').click().run(); assert not app.exception
    assert s['abm_design_locked'] is True
    assert s['locked_abm_payload']['dp_colors'][1][0] == 'red'
    frozen = deepcopy(s['locked_abm_payload'])
    # Locked canvases inspect without mutating authoring state.
    s['preview_abm_pending'] = dict(context='manual',
        context_token=view.event_token(s.filtered_state), dp_id=dp,
        selected_ids=[4], is_box=False, agent_id=None)
    app.run(); assert not app.exception
    assert s[f'subgrid_multiselect_{dp}'] == []
    assert s['locked_abm_payload'] == frozen
    assert not app.button(key='unlock_abm_design_btn').disabled


def test_spread_seed_and_result_browsing_move_with_the_color_block():
    mode = next(label for label, value in view.design._manual_abm_mode_options()
                if value != 'manual')
    app = ready(mode)
    s = app.session_state
    right = _column_with_subheader(app, 'Color Design')
    assert any(r.key == 'preview_abm_spread_view' for r in right.radio)
    assert any(b.key == 'preview_abm_clear_seeds' for b in right.button)
    assert any(b.label.strip() == 'Run spread' for b in right.button)
    # Spread settings stay with the block; animation settings are not removed.
    assert {w.key for w in right.slider} >= {'spread_abm_gif_fps', 'spread_abm_gif_dpi'}
    # Seed drawing on the canvas reaches the canonical seed state.
    s['preview_abm_pending'] = dict(context='seed',
        context_token=view.event_token(s.filtered_state), dp_id=None,
        selected_ids=[0, 3], is_box=True, agent_id=None)
    app.run(); assert not app.exception
    assert view.design.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state']) == [0, 3]
    button(app, 'Clear seeds').click().run(); assert not app.exception
    assert view.design.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state']) == []
    button(app, 'Run spread').click().run(timeout=90); assert not app.exception
    assert s['spread_abm_result'] is not None
    app.radio(key='preview_abm_spread_view').set_value('Spread Result').run()
    assert not app.exception
    assert view.canvas_context(s.filtered_state) == ('result', None)
    slider = app.slider(key='spread_abm_preview_decision_point')
    assert slider.max >= 2
    slider.set_value(2).run(); assert not app.exception
    assert s['spread_abm_preview_decision_point'] == 2
    assert view.canvas_context(s.filtered_state) == ('result', None)


def test_active_run_guard_keeps_canvas_without_authoring_or_inspection():
    app = ready()
    app.session_state['simulation_headless_project_active'] = True
    app.run(); assert not app.exception
    assert any(m.value == ':gray-badge[:material/lock: Read only during a run]'
               for m in app.markdown)
    assert len(app.get('plotly_chart')) == 1
    assert not any(h.value in {'Grid inspector', 'Color Design', 'Spawn Design'}
                   for h in app.subheader)
    assert not any(e.label == 'Production PNG preview' for e in app.expander)
    assert not [b for b in app.button if b.label.strip() in
                {'Apply Color', 'Save DP grid', 'Lock ABM Design',
                 'Save Layer Spawn', 'Lock Spawn Design'}]
    # Parameters keeps its inspection presentation during a run.
    app.radio(key='preview_abm_stage').set_value('Parameters').run()
    assert not app.exception
    assert any(h.value == 'Grid inspector' for h in app.subheader)
    assert not any(e.label == 'Production PNG preview' for e in app.expander)
    assert len(app.get('plotly_chart')) == 1


def test_spawn_color_result_context_mounts_no_media_and_builds_no_gif():
    from simulation_engine.spread_modules import render_result
    mode = next(label for label, value in view.design._manual_abm_mode_options()
                if value != 'manual')
    with patch.object(render_result, 'build_spread_result_gif') as media:
        app = ready(mode)
        button(app, 'Run spread').click().run(timeout=90); assert not app.exception
        assert app.session_state['spread_abm_result'] is not None
        app.radio(key='preview_abm_spread_view').set_value('Spread Result').run()
        assert not app.exception
        assert view.canvas_context(
            app.session_state.filtered_state) == ('result', None)
        # The Spawn & Color result context mounts neither media expander and
        # never constructs GIF media: computed frames stay chart-only.
        assert not [e for e in app.expander
                    if e.label in {'Production PNG preview', 'Animation'}]
        assert media.call_count == 0
        # Parameters keeps the inspector without duplicating the canvas as PNG.
        # The Animation expander remains result-only.
        app.radio(key='preview_abm_stage').set_value('Parameters').run()
        assert not app.exception
        assert any(h.value == 'Grid inspector' for h in app.subheader)
        assert not any(e.label == 'Production PNG preview' for e in app.expander)
        assert not [e for e in app.expander if e.label == 'Animation']
        assert media.call_count == 0
