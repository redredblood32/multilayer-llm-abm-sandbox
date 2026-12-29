from copy import deepcopy
from unittest.mock import patch

import pytest

from simulation_artifacts import ArtifactRepository
from simulation_artifacts.models import ArtifactSnapshot
from simulation_engine.headless.api import _validated_step_0_plan
from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.sub_agents.pathway_retrieval import (
    OPENROUTER_OPENAI_EMBEDDING_MODEL,
    normalize_pathway_embeddings,
)
from tests.fragment_app_test import FragmentAppTest
from tests.test_dashboard_workflow_integration import workflow_app
from tests.test_authoring_checkpoint_service import _sections, _state
from tests.test_llm_workspace_view import APP, cloud_keys


def test_selected_embedding_survives_router_lock_and_design_reload(tmp_path, cloud_keys):
    app_file = tmp_path / 'embedding_router.py'
    app_file.write_text(APP)
    app = FragmentAppTest.from_file(app_file).run()
    app.radio(key=view.PREFIX + 'group').set_value('Agent').run()
    app.radio(key=view.PREFIX + 'role').set_value(view.EMBEDDING_EDITOR).run()
    assert not app.exception
    app.selectbox(key=view.PREFIX + 'embedding_model').set_value(OPENROUTER_OPENAI_EMBEDDING_MODEL).run()
    app.radio(key=view.PREFIX + 'role').set_value('agent.summary').run()
    app.radio(key=view.PREFIX + 'role').set_value(view.EMBEDDING_EDITOR).run()
    app.button(key=view.PREFIX + 'lock_agent').click().run()
    assert not app.exception
    assert app.selectbox(key=view.PREFIX + 'embedding_model').disabled
    assert not any('dimension' in field.label.lower() for field in app.number_input)
    expected = normalize_pathway_embeddings({'model_name': OPENROUTER_OPENAI_EMBEDDING_MODEL})
    bundle = deepcopy(app.session_state['sim_engine_llm_configuration'])
    assert bundle['pathway_embeddings'] == expected
    repo = ArtifactRepository(tmp_path / 'runtime')
    pid = repo.create_project('Router embedding model').project_id
    sections = _sections(_state(pid))
    sections['llm_configuration'] = bundle
    snapshot = ArtifactSnapshot(source_run_id='model_selection', status='draft', **sections)
    record = repo.save(snapshot, project_id=pid, name='Embedding selection')
    with patch.object(panel.st, 'session_state', {}):
        loaded = repo.load(record.artifact_id).snapshot.llm_configuration
        panel.restore_sim_engine_llm_artifact_state(loaded)
        assert panel.collect_sim_engine_llm_configuration(panel.st.session_state) == bundle
        legacy = dict(loaded)
        del legacy['pathway_embeddings']
        panel.restore_sim_engine_llm_artifact_state(legacy)
        assert 'pathway_embeddings' not in panel.collect_sim_engine_llm_configuration(panel.st.session_state)


def test_headless_validates_width_before_launch():
    descriptor = normalize_pathway_embeddings({'model_name': OPENROUTER_OPENAI_EMBEDDING_MODEL})
    plan = {'run_config': {'run_id': 'embed_test', 'pathway_embeddings': descriptor}}
    assert _validated_step_0_plan(plan)[0]['run_config']['pathway_embeddings'] == descriptor
    descriptor['effective_dimensions'] = 4096
    with pytest.raises(ValueError, match='effective_dimensions'):
        _validated_step_0_plan(plan)


def test_dashboard_run_freezes_selected_embeddings(workflow_app, monkeypatch):
    from simulation_engine import headless
    from tests.test_dashboard_workflow_integration import advance_to_policies, set_group_provider
    from tests.test_dashboard_topology_integration import button
    from tests.test_dashboard_project_integration import repository

    app = workflow_app
    advance_to_policies(app, configure_llm=False)
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    button(app, 'Execution').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    button(app, 'LLM Models').click().run()
    set_group_provider(app, 'agent', 'Ollama')
    (panel.CONFIG_DIR / 'openrouter.json').write_text('{"apikey":"offline-test"}')
    app.radio(key=view.PREFIX + 'role').set_value(view.EMBEDDING_EDITOR).run()
    app.selectbox(key=view.PREFIX + 'embedding_model').set_value(OPENROUTER_OPENAI_EMBEDDING_MODEL).run()
    button(app, 'Lock Agent LLM Configuration').click().run()
    assert app.session_state['llm_locked']
    button(app, 'Run').click().run()
    submitted = []

    def capture(runtime_root, package_root, project_id, plan, *, save_design_artifact, **_kwargs):
        saved = repository().load(save_design_artifact()).snapshot
        assert saved.llm_configuration['pathway_embeddings'] == plan['run_config']['pathway_embeddings']
        assert saved.llm_configuration['agent']['decomposition']['provider'] == 'ollama'
        submitted.append(plan['run_config']['pathway_embeddings'])

    monkeypatch.setattr(headless, 'start_simulation_run', capture)
    app.run()
    app.button(key='run_simulation_btn').click().run()
    assert not app.exception
    assert submitted == [normalize_pathway_embeddings({'model_name': OPENROUTER_OPENAI_EMBEDDING_MODEL})]
