"""Preview-only guards/caches preserve production algorithms and owners."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from simulation_engine.interface_designs import abm_workspace_view as view
from simulation_engine.interface_designs import abm_grid_design_section as design
from simulation_engine.interface_designs import abm_spawn_design as spawn
from simulation_engine.spread_modules import integration_helpers as spread
from simulation_engine.spread_modules.spread_registry import list_spread_module_specs, default_params_for_module, run_spread_module


def state():
    return dict(active_simulation_project_id='p',active_run_id='r',grid_lock=True,
        locked_grid_size=8,locked_subgrid_size=4,abm_authoring_mode='manual',
        is_network_locked=True,abm_spawn_design_locked=True,abm_design_locked=False,
        decision_points=[dict(id='dp1',name='Decision point 1')],dp_colors={'dp1':{}},
        dp_is_saved={'dp1':True},preview_abm_stage='Spawn & Color')


@pytest.mark.parametrize('context', ['inspection', 'result'])
@pytest.mark.parametrize('preview_point', [None, 1, 2])
def test_restored_empty_preview_uses_first_frame_without_changing_design(context, preview_point):
    s = state()
    s.update(abm_design_locked=True, spread_abm_preview_decision_point=preview_point)
    before = deepcopy(s)
    maps = {1: {0: 'red'}, 2: {0: 'blue'}}
    with patch.object(view.st, 'session_state', s), patch.object(view, 'canvas_context', return_value=(context, None)), patch.object(view, '_frame_maps', return_value=maps):
        colors, selection = view._colors_and_selection(8, 4)
    assert colors == maps[preview_point or 1]
    assert selection == []
    assert s == before


def test_result_controls_initialize_empty_restored_preview():
    class Session(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    s = Session(state())
    s.update(abm_design_locked=True, spread_abm_preview_decision_point=None)
    with patch.object(view.st, 'session_state', s), patch.object(view, '_frame_maps', return_value={1: {}, 2: {}}), patch.object(view.st, 'radio'), patch.object(view.st, 'slider') as slider:
        view._result_controls()
    assert s.spread_abm_preview_decision_point == 1
    slider.assert_called_once_with('Preview decision point', 1, 2, key='spread_abm_preview_decision_point')


def test_replacement_clears_ui_caches_only_and_preserves_restored_authority():
    s=state(); view.reconcile_context(s)
    s.update(preview_abm_pending={'selected_ids':[1]},preview_abm_spawn_cache=('old',{}),preview_abm_dp_id='obsolete')
    s['active_run_id']='restored'; s['dp_colors']={'restored':{0:'red'}}
    view.reconcile_context(s)
    assert not any(k in s for k in ['preview_abm_pending','preview_abm_spawn_cache','preview_abm_dp_id'])
    assert s['dp_colors']=={'restored':{0:'red'}}


def test_tokens_change_for_content_context_and_locks_but_not_inspection():
    s=state(); view.reconcile_context(s); initial=view.event_token(s)
    s['preview_abm_inspected_subgrid']=2
    assert view.event_token(s)==initial
    for key,value in [('dp_colors',{'dp1':{0:'red'}}),('abm_design_locked',True),('preview_abm_stage','Parameters'),('simulation_headless_project_active',True)]:
        other=deepcopy(s);other[key]=value
        assert view.event_token(other)!=initial


def test_preview_requires_saved_manual_points_without_changing_native_lock():
    s=state(); assert view.preview_lock_issue(s) is None
    s['dp_is_saved']['dp1']=False
    assert 'Save every' in view.preview_lock_issue(s)
    assert s['abm_design_locked'] is False


@pytest.mark.parametrize('module_id',[x.module_id for x in list_spread_module_specs()])
def test_spread_freshness_ignores_media_but_tracks_computation(module_id):
    s=state();s.update(abm_authoring_mode='spread:'+module_id,spread_abm_seed_value=42,
        spread_abm_crawl_colors_ordered=['yellow','red'],spread_abm_seed_state={0:True},
        spread_abm_module_params=default_params_for_module(module_id),
        spread_abm_transition_delays={},spread_abm_transition_probabilities={},spread_abm_transition_thresholds={})
    s['spread_abm_result']=SimpleNamespace(module_id=module_id)
    s['spread_abm_active_signature']=spread.build_run_input_signature(grid_size=8,subgrid_size=4,seed=42,
        crawl_colors=['yellow','red'],initial_seed_subgrid_ids=[0],module_params=s['spread_abm_module_params'],gif_fps=4,gif_dpi=120)
    assert view.preview_lock_issue(s) is None
    s.update(spread_abm_gif_fps=10,spread_abm_gif_dpi=180,spread_abm_preview_decision_point=3)
    assert view.preview_lock_issue(s) is None
    for key,val in [('spread_abm_seed_value',43),('spread_abm_seed_state',{0:True,1:True}),('spread_abm_crawl_colors_ordered',['red','yellow'])]:
        changed=deepcopy(s); changed[key]=val
        assert 'changed' in view.preview_lock_issue(changed)
    s['spread_abm_result']=SimpleNamespace(module_id='other')
    assert 'changed' in view.preview_lock_issue(s)


def test_spawn_cache_exact_native_output_is_detached_session_local():
    specs=[spawn.SpawnLayerSpec(1,'one','One',('a','b'),('resident',))]
    args=dict(layer_specs=specs,configs={'1':spawn.default_spawn_config()},grid_size=8,subgrid_size=4,cell_capacity=2)
    s={'abm_spawn_seed':0}; original=spawn.generate_initial_positions
    with patch.object(view.st,'session_state',s),patch.object(spawn,'generate_initial_positions',wraps=original) as generate:
        first=view.cached_generation(**args);second=view.cached_generation(**args)
        assert generate.call_count==1
        assert first==second==original(specs,args['configs'],grid_size=8,subgrid_size=4,cell_capacity=2,seed=0)
        first.positions['a'][0]=999
        assert view.cached_generation(**args).positions['a'][0]!=999
        s['abm_spawn_seed']=42; view.cached_generation(**args)
        assert generate.call_count==2
        args['configs']['1']['pattern']='linear'
        args['configs']['1']['line_preset']='north_edge';args['configs']['1']['strength']=.5
        view.cached_generation(**args); assert generate.call_count==3
    with patch.object(view.st,'session_state',{'abm_spawn_seed':0}),patch.object(spawn,'generate_initial_positions',wraps=original) as generate:
        view.cached_generation(**args);assert generate.call_count==1


@pytest.mark.parametrize('module_id',[x.module_id for x in list_spread_module_specs()])
@pytest.mark.parametrize('seeds',[[],[0,3]])
def test_native_spread_runs_are_reproducible_and_empty_initial_frame_white(module_id,seeds):
    params=default_params_for_module(module_id); params['steps']=3
    request=spread.build_demo_request(module_id=module_id,grid_size=8,subgrid_size=4,seed=42,
        crawl_colors=['yellow','red'],initial_seed_subgrid_ids=seeds,module_params=params,
        transition_delays={},transition_spread_probabilities={},transition_thresholds={})
    first=run_spread_module(module_id,request);second=run_spread_module(module_id,request)
    assert first==second
    if not seeds: assert set(first.frames[0].subgrid_colors.values())=={'white'}


def test_dense_five_layers_preserve_every_position_and_batch_display():
    from simulation_engine.interface_designs.abm_canvas_view import build_grid_figure
    specs=[spawn.SpawnLayerSpec(i,str(i),f'Layer {i}',tuple(f'a{i}-{j}' for j in range(200)),('Resident','Worker')) for i in range(1,6)]
    configs={s.state_key:spawn.default_spawn_config() for s in specs}
    kwargs=dict(layer_specs=specs,configs=configs,grid_size=20,subgrid_size=5,cell_capacity=2)
    with patch.object(view.st,'session_state',{'abm_spawn_seed':42}):
        result=view.cached_generation(**kwargs)
    assert len(result.positions)==1000
    assert result==spawn.generate_initial_positions(specs,configs,grid_size=20,subgrid_size=5,cell_capacity=2,seed=42)
    rows=spawn.locked_position_rows(positions=result.positions,layer_specs=specs)
    types={a:('Resident' if i%2 else 'Worker') for i,a in enumerate(result.positions)}
    fig=build_grid_figure(grid_size=20,subgrid_size=5,colors={},spawn_position_rows=rows,spawn_layer_specs=specs,agent_type_by_id=types,
        shape_cells_by_layer=result.shape_cells_by_layer,shape_colors_by_layer=spawn.spawn_layer_colors(specs))
    traces=[t for t in fig.data if t.name in {'Resident','Worker'}]
    assert sum(len(t.x) for t in traces)==1000
    assert len(traces)==2
    assert len(fig.data)<=12  # +1 batched subgrid-label trace (replaced per-tile annotations)
    assert len(fig.to_json())<250_000


def test_seed_event_uses_canonical_store_and_locked_or_stale_events_cannot_paint():
    s=state();s.update(abm_authoring_mode='spread:spread',spread_abm_seed_state={})
    view.reconcile_context(s);s['preview_abm_stage']='Spawn & Color'
    context,dp=view.canvas_context(s)
    def queue(ids,token=None,box=False):
        s['preview_abm_pending']=dict(context=context,context_token=token or view.event_token(s),dp_id=dp,selected_ids=ids,is_box=box,agent_id=None)
        view.consume_pending_event(s)
    queue([0,0]);assert spread.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state'])==[0]
    queue([1,2],box=True);assert spread.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state'])==[0,1,2]
    queue([0]);assert spread.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state'])==[1,2]
    old=view.event_token(s);s['spread_abm_crawl_colors_ordered']=['red','yellow'];queue([3],old)
    assert spread.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state'])==[1,2]
    s['abm_design_locked']=True;queue([3]);assert s['preview_abm_inspected_subgrid']==3
    assert spread.seed_subgrid_ids_from_seed_state(s['spread_abm_seed_state'])==[1,2]


def test_animation_cache_tracks_presentation_without_recomputing_frames():
    from tests.test_spread_rendering import _spread_result
    from simulation_engine.spread_modules import render_result
    result=_spread_result()
    s={'spread_abm_result':result,'spread_abm_active_signature':('computed',),'spread_abm_gif_fps':4,'spread_abm_gif_dpi':72}
    media=SimpleNamespace(gif_bytes=b'GIF89a')
    with patch.object(view.st,'session_state',s),patch.object(render_result,'build_spread_result_gif',return_value=media) as build:
        assert view._animation_for_result() is media
        assert view._animation_for_result() is media
        assert build.call_count==1
        s['spread_abm_gif_fps']=6
        view._animation_for_result();assert build.call_count==2
        assert s['spread_abm_result'] is result
