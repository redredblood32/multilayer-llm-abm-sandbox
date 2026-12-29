from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from simulation_engine.interface_designs import configuration_fragment_routing as routing
from simulation_engine.llm import llm_config_panel_sim_engine as llm
from tests.fragment_app_test import FragmentAppTest

@pytest.fixture
def state(monkeypatch):
    state = {}
    monkeypatch.setattr(routing.st, "session_state", state)
    monkeypatch.setattr(routing.st, "rerun", Mock())
    return state

def test_action_is_consumed_once_and_rechecks_availability(state):
    routing.route_configuration_event("owner", "lock")
    routing.st.rerun.assert_called_once_with("owner")
    with routing.configuration_render_context("owner"):
        assert not routing.configuration_action_triggered(False, "lock", allowed=False)
        assert not routing.configuration_action_triggered(False, "lock")
    assert routing._ACTION_KEY not in state

def test_hidden_action_is_discarded_even_when_render_fails(state):
    routing.route_configuration_event("owner", "hidden")
    with pytest.raises(ValueError), routing.configuration_render_context("owner"):
        raise ValueError("render failed")
    assert routing._ACTION_KEY not in state
    assert routing._OWNER.get() is None

@pytest.mark.parametrize("fragment_run,scope", [(True,"fragment"),(False,"app")])
def test_owner_flushes_once_using_legal_scope(state, monkeypatch, fragment_run, scope):
    monkeypatch.setattr(routing, "get_script_run_ctx", lambda **kw: SimpleNamespace(fragment_ids_this_run={"id"} if fragment_run else set()))
    with routing.configuration_render_context("owner"):
        routing.request_configuration_refresh("owner")
        routing.flush_configuration_refresh()
        routing.flush_configuration_refresh()
    routing.st.rerun.assert_called_once_with(scope=scope)

@pytest.mark.parametrize("owner",[None,"owner"])
def test_independent_invalidations_keep_full_app_barrier(state,owner):
    routing.request_configuration_refresh(owner)
    routing.st.rerun.assert_called_once_with()

def test_complete_configuration_flow_avoids_topology_and_preserves_latest_draft(monkeypatch):
    # Restore the fixture's provider isolation after this test.
    for name in ("_read_provider_config","_write_provider_config","_test_ollama_connection"):
        monkeypatch.setattr(llm,name,getattr(llm,name))
    monkeypatch.setenv("SIM_CONFIGURATION_AGENTS","4")
    monkeypatch.delenv("SIM_CONFIGURATION_STAGE",raising=False)
    app=FragmentAppTest.from_file(Path(__file__).parent/"fixtures/configuration_workspace_harness.py").run()
    def act(key=None,label=None,prefix=None,full_runs=1):
        button=app.button(key=key) if key else next(b for b in app.button if (b.label==label if label else str(b.key).startswith(prefix)))
        assert not button.disabled
        button.click().run()
        assert not app.exception
        assert app.session_state.fixture_full_runs == full_runs
        assert app.session_state.fixture_topology_runs == full_runs
    role=llm.AGENT_NAMESPACES['task_planner']
    app.number_input(key=llm._key("timeout",role)).set_value(137).run()
    assert app.session_state.fixture_owner_runs==1
    act('preview_llm_lock_agent')
    assert app.session_state[llm._key("timeout",role)]==137
    grid = app.selectbox(key="grid_subgrid_size")
    assert grid.proto.options[grid.proto.default] == "8 x 4"
    act(label="Lock grid size")
    act(prefix="abm_spawn_save_layer_")
    act("abm_spawn_lock_btn")
    act(prefix="save_button_")
    act("lock_abm_design_btn")
    act("lock_lifecycle_configuration_btn")
    act("lock_exposure_design_btn")
    assert list(app.slider(key="sim_loop_canvas_zoom").proto.default) == [100]
    act("sim_loop_add_tag_btn")
    act("lock_sim_loop_btn")
    assert app.session_state.sim_loop_locked
    assert any(h.value=="Run Simulation" for h in app.subheader)
    assert app.button(key="unlock_abm_design_btn").disabled
    act("unlock_sim_loop_btn")
    act("unlock_exposure_design_btn")
    act("unlock_lifecycle_configuration_btn")
    act("unlock_abm_design_btn")
    act("abm_spawn_unlock_btn")
    next(b for b in app.button if b.label.startswith("Unlock grid size")).click().run()
    # The last group also releases the provider mirror, so Network controls
    # require the existing full-app synchronization barrier.
    act('preview_llm_unlock_agent', full_runs=2)
    assert not app.session_state.llm_locked
    assert not app.session_state.provider_locked

@pytest.mark.parametrize("locked_count,unlocking,expected",[(0,False,True),(3,False,False),(8,False,True),(9,True,True),(3,True,False),(1,True,True)])
def test_role_callback_routes_only_current_shared_gate_changes(monkeypatch,locked_count,unlocking,expected):
    roles=list(llm._role_namespaces())
    state={llm._key("llm_locked",r):i<locked_count for i,r in enumerate(roles)}
    namespace=roles[0] if unlocking else roles[-1]
    monkeypatch.setattr(llm.st,"session_state",state)
    route=Mock();monkeypatch.setattr(llm,"route_configuration_event",route)
    llm._route_role_configuration_event("owner",namespace,"action")
    assert route.called is expected
