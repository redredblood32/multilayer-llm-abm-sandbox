from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import pytest
from tests.fragment_app_test import FragmentAppTest
from simulation_engine.interface_designs import abm_spawn_design as spawn
from simulation_engine.interface_designs import abm_workspace_view as view

HARNESS=Path(__file__).parent/'fixtures/abm_preview_harness.py'

def button(app,label):return next(w for w in app.button if w.label.strip()==label)

def ready(mode=None):
    app=FragmentAppTest.from_file(HARNESS,default_timeout=40).run()
    assert not app.exception
    if mode is not None:
        app.selectbox(key='abm_authoring_mode_label').set_value(mode).run();assert not app.exception
    button(app,'Lock grid size').click().run();assert not app.exception
    app.radio(key='preview_abm_stage').set_value('Spawn & Color').run();assert not app.exception
    button(app,'Save Layer Spawn').click().run()
    button(app,'Lock Spawn Design').click().run();assert not app.exception
    return app

def test_parameters_invalid_pair_and_reset():
    app=FragmentAppTest.from_file(HARNESS,default_timeout=40).run()
    app.selectbox(key='grid_subgrid_size').set_value((10,4)).run()
    button(app,'Lock grid size').click().run()
    assert not app.exception and not app.session_state['grid_lock']
    assert any('divide' in str(w.value).lower() for w in list(app.warning)+list(app.markdown))
    app.selectbox(key='grid_subgrid_size').set_value((20,1)).run()
    button(app,'Lock grid size').click().run();assert not app.exception
    button(app,'Unlock grid size and reset ABM design').click().run();assert not app.exception
    app.selectbox(key='grid_subgrid_size').set_value((8,4)).run()
    button(app,'Lock grid size').click().run();assert not app.exception
    assert app.session_state['locked_grid_size']==8

def test_manual_canvas_events_apply_saved_lock_and_locked_inspection():
    app=ready(); dp=app.session_state['decision_points'][0]['id']
    def event(ids,box=False):
        s=app.session_state
        s['preview_abm_pending']=dict(context='manual',context_token=view.event_token(s.filtered_state),dp_id=dp,selected_ids=ids,is_box=box,agent_id=None)
        app.run();assert not app.exception
    event([0,0]); assert app.session_state[f'subgrid_multiselect_{dp}']==[0]
    event([1,2],True);assert set(app.session_state[f'subgrid_multiselect_{dp}'])=={0,1,2}
    event([0]);assert set(app.session_state[f'subgrid_multiselect_{dp}'])=={1,2}
    app.selectbox(key=f'color_select_{dp}').set_value('red').run()
    button(app,'Apply Color').click().run();assert not app.exception
    assert app.session_state['dp_colors'][dp][1]=='red'
    assert app.session_state[f'subgrid_multiselect_{dp}']==[]
    assert button(app,'Lock ABM Design').disabled
    button(app,'Save DP grid').click().run()
    button(app,'Lock ABM Design').click().run();assert not app.exception
    assert app.session_state['abm_design_locked']
    frozen=deepcopy(app.session_state['locked_abm_payload'])
    event([3]);assert app.session_state[f'subgrid_multiselect_{dp}']==[]
    assert app.session_state['locked_abm_payload']==frozen
    app.session_state['lifecycle_locked']=True;app.run()
    assert button(app,'Unlock ABM Design').disabled

def test_inspection_reuses_spawn_and_inactive_parameters_have_no_spawn_builder():
    native=spawn.generate_initial_positions
    with patch.object(spawn,'generate_initial_positions',wraps=native) as generate:
        app=FragmentAppTest.from_file(HARNESS,default_timeout=40).run()
        assert generate.call_count==0
        button(app,'Lock grid size').click().run()
        app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
        initial=generate.call_count
        app.radio(key='preview_abm_selection_mode').set_value('Box').run()
        assert generate.call_count==initial
        button(app,'Save Layer Spawn').click().run()
        button(app,'Lock Spawn Design').click().run()
        assert generate.call_count>initial # authoritative native lock recomputation
        assert not app.exception


@pytest.mark.parametrize('mode',[label for label,value in view.design._manual_abm_mode_options() if value!='manual'])
def test_spread_canvas_native_run_and_freshness(mode):
    app=ready(mode)
    assert not any(w.label=='Subgrids' for w in app.multiselect)
    module=view.design._spread_module_id_from_mode(app.session_state['abm_authoring_mode'])
    step=next(w for w in list(app.number_input)+list(app.slider) if w.key==f'spread_abm_param_{module}_steps')
    step.set_value(2).run();assert not app.exception
    app.number_input(key='spread_abm_seed_value').set_value(42).run()
    app.slider(key='spread_abm_gif_dpi').set_value(72).run()
    button(app,'Clear seeds').click().run()
    s=app.session_state
    s['preview_abm_pending']=dict(context='seed',context_token=view.event_token(s.filtered_state),dp_id=None,selected_ids=[0,3],is_box=True,agent_id=None)
    app.run();assert not app.exception
    assert view.design.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state'])==[0,3]
    button(app,'Run spread').click().run(timeout=90);assert not app.exception
    assert s['spread_abm_result'] is not None
    assert view.preview_lock_issue(s.filtered_state) is None
    app.radio(key='preview_abm_spread_view').set_value('Spread Result').run();assert not app.exception
    app.slider(key='spread_abm_preview_decision_point').set_value(2).run()
    app.slider(key='spread_abm_gif_fps').set_value(5).run()
    assert view.preview_lock_issue(s.filtered_state) is None
    app.number_input(key='spread_abm_seed_value').set_value(43).run()
    assert button(app,'Lock ABM Design').disabled
    button(app,'Run spread').click().run(timeout=90);assert not app.exception
    button(app,'Lock ABM Design').click().run();assert not app.exception
    assert s['abm_design_locked']
    frozen=deepcopy(s['locked_abm_payload'])
    s['spread_abm_result']=None
    app.run();assert not app.exception
    assert s['locked_abm_payload']==frozen
    assert app.radio(key='preview_abm_spread_view').value=='Spread Result'


def test_active_run_keeps_inspection_without_authoring():
    app=ready();app.session_state['simulation_headless_project_active']=True;app.run()
    assert not app.exception
    assert not any(w.label in {'Apply Color','Lock ABM Design','Save Layer Spawn'} for w in app.button)
    assert len(app.get('plotly_chart'))==1


def test_empty_spawn_retains_no_agent_lock_path():
    app=FragmentAppTest.from_file(HARNESS,default_timeout=40).run()
    app.session_state['layer_']=[];app.session_state['agent_descriptors']={}
    button(app,'Lock grid size').click().run()
    app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
    assert not app.exception
    button(app,'Lock Spawn Design').click().run();assert not app.exception
    assert app.session_state['abm_spawn_design_locked']


def test_independent_manual_points_copy_clear_and_final_remove():
    app=ready();s=app.session_state;first=s['decision_points'][0]['id']
    assert not any(w.label=='Subgrids' for w in app.multiselect)
    def choose(ids):
        dp=s['preview_abm_dp_id']
        s['preview_abm_pending']=dict(context='manual',context_token=view.event_token(s.filtered_state),dp_id=dp,selected_ids=ids,is_box=True,agent_id=None)
        app.run();assert not app.exception
    choose([0]);app.selectbox(key=f'color_select_{first}').set_value('red').run()
    button(app,'Apply Color').click().run();button(app,'Save DP grid').click().run()
    button(app,'Add new decision point').click().run();assert not app.exception
    second=s['decision_points'][-1]['id'];assert second!=first
    # Adding selects the new point immediately; it inherits the saved colors.
    assert s['preview_abm_dp_id']==second
    assert s['dp_colors'][second][0]=='red'
    app.radio(key='preview_abm_dp_id').set_value(first).run()
    choose([1])
    app.radio(key='preview_abm_dp_id').set_value(second).run()
    choose([2])
    assert s[f'subgrid_multiselect_{first}']==[1]
    assert s[f'subgrid_multiselect_{second}']==[2]
    # Clear the first DP's staged selection by selecting it again on the grid.
    assert not any(w.label == 'Clear selection' for w in app.button)
    app.radio(key='preview_abm_dp_id').set_value(first).run()
    s['preview_abm_pending']=dict(context='manual', context_token=view.event_token(s.filtered_state),
        dp_id=first, selected_ids=[1], is_box=True, agent_id=None)
    app.run();assert not app.exception
    assert s[f'subgrid_multiselect_{first}']==[] and s[f'subgrid_multiselect_{second}']==[2]
    app.radio(key='preview_abm_dp_id').set_value(second).run()
    button(app,'Remove decision point').click().run();assert not app.exception
    assert [d['id'] for d in s['decision_points']]==[first]
    assert not any(w.label=='Remove decision point' for w in app.button)


def test_add_manual_point_selects_its_radio_editor_and_canvas():
    import json
    from simulation_engine.contracts.abm_colors import ABM_COLOR_ORDER

    app = ready()
    state = app.session_state
    first = state['decision_points'][0]['id']

    def paint_first_tile(dp_id, color):
        state['preview_abm_pending'] = dict(
            context='manual', context_token=view.event_token(state.filtered_state),
            dp_id=dp_id, selected_ids=[0], is_box=False, agent_id=None,
        )
        app.run()
        app.selectbox(key=f'color_select_{dp_id}').set_value(color).run()
        button(app, 'Apply Color').click().run()
        button(app, 'Save DP grid').click().run()
        assert not app.exception

    def assert_view(dp_id, color, caption):
        assert not app.exception
        assert app.radio(key='preview_abm_dp_id').value == dp_id
        assert button(app, 'Apply Color').key == f'apply_color_{dp_id}'
        assert any(item.value == caption for item in app.caption)
        chart = json.loads(app.get('plotly_chart')[0].proto.spec)
        tiles = next(trace for trace in chart['data'] if trace['name'] == 'tiles')
        assert ABM_COLOR_ORDER[tiles['z'][0][0]] == color

    paint_first_tile(first, 'red')
    button(app, 'Add new decision point').click().run()
    second = state['decision_points'][-1]['id']
    assert_view(second, 'red', 'Unsaved changes')

    paint_first_tile(second, 'blue')
    assert_view(second, 'blue', 'Saved')
    app.radio(key='preview_abm_dp_id').set_value(first).run()
    assert_view(first, 'red', 'Saved')
    app.radio(key='preview_abm_dp_id').set_value(second).run()
    assert_view(second, 'blue', 'Saved')

    app.radio(key='preview_abm_dp_id').set_value(first).run()
    button(app, 'Add new decision point').click().run()
    first_point, second_point, third_point = state['decision_points']
    assert [first_point['id'], second_point['id']] == [first, second]
    assert third_point['id'] not in (first, second)
    assert_view(third_point['id'], 'blue', 'Unsaved changes')


def test_closed_png_and_inactive_manual_bodies_do_no_drawing_work():
    with patch.object(view.design,'_render_cached_abm_grid') as png:
        app=ready()
        assert not app.exception
        assert png.call_count==0
        assert len(app.get('plotly_chart'))==1
        assert len([w for w in app.selectbox if w.label=='Color'])==1
        assert not any(w.label=='Subgrids' for w in app.multiselect)


def test_closed_animation_does_not_build_gif():
    from simulation_engine.spread_modules import render_result
    mode=next(label for label,value in view.design._manual_abm_mode_options() if value!='manual')
    with patch.object(view.design,'run_spread_demo_with_optional_gif',side_effect=AssertionError('eager media')) as eager, patch.object(render_result,'build_spread_result_gif') as media:
        app=ready(mode)
        module=view.design._spread_module_id_from_mode(app.session_state['abm_authoring_mode'])
        step=next(w for w in list(app.number_input)+list(app.slider) if w.key==f'spread_abm_param_{module}_steps')
        step.set_value(2).run()
        button(app,'Run spread').click().run();assert not app.exception
        assert app.session_state['spread_abm_result'] is not None
        app.radio(key='preview_abm_spread_view').set_value('Spread Result').run()
        assert not app.exception
        assert eager.call_count==media.call_count==0


def test_switching_spread_modules_rehydrates_disposable_membership_widget():
    labels=[label for label,value in view.design._manual_abm_mode_options() if value!='manual']
    app=ready(labels[0])
    for label in (labels[1],labels[0]):
        app.radio(key='preview_abm_stage').set_value('Parameters').run()
        app.selectbox(key='abm_authoring_mode_label').set_value(label).run()
        app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
        assert not app.exception
        widget=next(w for w in app.multiselect if w.label=='Crawl colors')
        assert widget.value==list(view.design.DEFAULT_CRAWL_COLORS)
        widget.set_value(['red','blue']).run()
        assert app.session_state['spread_abm_crawl_colors_ordered']==['red','blue']
        app.radio(key='preview_abm_stage').set_value('Parameters').run()
        app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
        assert next(w for w in app.multiselect if w.label=='Crawl colors').value==['red','blue']
