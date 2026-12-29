from pathlib import Path
import pytest
from tests.fragment_app_test import FragmentAppTest
from simulation_engine.interface_designs import project_popup as popup
INTERFACE = Path(__file__).resolve().parents[1]/'simulation_engine/interface_designs/interface_v0.0004_1.py'
def button(app,label): return next(b for b in app.button if b.label==label)
@pytest.fixture
def app(tmp_path,monkeypatch):
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT',str(tmp_path/'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT',str(tmp_path/'artifacts'))
    import streamlit as st
    monkeypatch.setattr(st, 'toast', lambda *a, **k: None)  # AppTest cannot merge toast/dialog deltas.
    return FragmentAppTest.from_file(INTERFACE,default_timeout=60)
def test_preview_toolbar_default_and_layer_add(app):
    app.session_state['simulation_dashboard_layout']='Original'
    app.run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_layout']=='Preview'
    assert not any(r.label=='Dashboard layout' for r in app.radio)
    assert not next(t for t in app.toggle if t.label=='Static chart').value
    assert len([b for b in app.button if b.label=='Add Layer'])==1
    button(app,'Add Layer').click().run()
    assert not app.exception
    assert len(app.session_state['layer_'])==1
    button(app,'Add Layer').click().run()
    assert not app.exception
    assert len(app.session_state['layer_'])==2
    assert not any(e.label=='Simulation Project' for e in app.expander)
def test_popup_forms_and_close_preserve_workspace(app):
    app.run()
    button(app,'Add Layer').click().run()
    count=len(app.session_state['layer_'])
    button(app,'Project & artefacts').click().run()
    assert not app.exception
    button(app,'Rename project').click().run()
    assert not app.exception
    assert app.session_state[popup.VIEW_KEY][0]=='_rename_simulation_project_dialog'
    button(app,'Back to project').click().run()
    assert not app.exception
    button(app,'+ New project').click().run()
    assert not app.exception
    app.text_input(key='project_popup_new_name').set_value('Second project').run()
    button(app,'Back to project').click().run()
    assert not app.exception
    assert len(app.session_state['layer_'])==count
    app.session_state[popup.OPEN_KEY]=False
    app.run()
    button(app,'Project & artefacts').click().run()
    button(app,'+ New project').click().run()
    assert not app.exception
    assert app.text_input(key='project_popup_new_name').value=='Second project'
def test_backend_original_still_available(app):
    app.session_state['_simulation_dashboard_layout_override']='Original'
    app.run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_layout']=='Original'
    assert not any(r.label=='Dashboard layout' for r in app.radio)
    assert any(e.label=='Simulation Project' for e in app.expander)


def test_popup_save_restore_and_rename(app, monkeypatch):
    from tests.test_dashboard_project_integration import repository, layers_snapshot
    from simulation_artifacts.repository import ArtifactRepository
    app.run()
    button(app, 'Add Layer').click().run()
    saved = layers_snapshot(app)
    button(app, 'Project & artefacts').click().run()
    button(app, 'Save').click().run()
    assert not app.exception
    project_id = app.session_state['active_simulation_project_id']
    record = repository().discover(project_id).records[0]
    button(app, 'Rename project').click().run()
    app.text_input(key=f'rename_simulation_project_name_{project_id}').set_value('Renamed project')
    button(app, 'Save').click().run()
    assert not app.exception and popup.VIEW_KEY not in app.session_state
    assert repository().list_projects()[0].name == 'Renamed project'
    app.session_state[popup.OPEN_KEY] = False
    app.run()
    button(app, 'Add Layer').click().run()
    assert layers_snapshot(app) != saved
    button(app, 'Project & artefacts').click().run()
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    loads = []
    original = ArtifactRepository.load
    def counted(self, artifact_id):
        loads.append(artifact_id)
        return original(self, artifact_id)
    monkeypatch.setattr(ArtifactRepository, 'load', counted)
    button(app, 'Load artifact').click().run()
    assert not app.exception
    assert not app.session_state.filtered_state.get(popup.OPEN_KEY)
    assert 'pending_simulation_artifact_load' not in app.session_state
    assert layers_snapshot(app) == saved
    assert loads == [record.artifact_id]
    app.run()
    assert loads == [record.artifact_id] and layers_snapshot(app) == saved


def test_new_project_applies_once_and_failed_form_keeps_value(app, monkeypatch):
    from simulation_artifacts.repository import ArtifactRepository
    from tests.test_dashboard_project_integration import repository
    app.run()
    button(app, 'Add Layer').click().run()
    button(app, 'Project & artefacts').click().run()
    button(app, '+ New project').click().run()
    app.text_input(key='project_popup_new_name').set_value('New project')
    original = ArtifactRepository.create_project
    def failed(*args, **kwargs):
        raise OSError('fixture write failure')
    monkeypatch.setattr(ArtifactRepository, 'create_project', failed)
    button(app, 'Create project').click().run()
    assert not app.exception
    assert app.text_input(key='project_popup_new_name').value == 'New project'
    assert len(app.session_state['layer_']) == 1
    monkeypatch.setattr(ArtifactRepository, 'create_project', original)
    button(app, 'Create project').click().run()
    assert not app.exception
    assert not app.session_state.filtered_state.get(popup.OPEN_KEY)
    assert 'pending_simulation_project_switch' not in app.session_state
    assert app.session_state['layer_'] == []
    app.run()
    assert len(repository().list_projects()) == 2


def test_closed_popup_skips_discovery_and_locked_toolbar_keeps_toggles(app, monkeypatch):
    from simulation_artifacts.repository import ArtifactRepository
    from simulation_engine.shared import pre_simulation_project_reader as reader
    monkeypatch.setattr(ArtifactRepository, 'list_metadata', lambda *a, **k: pytest.fail('closed catalogue discovery'))
    monkeypatch.setattr(reader, 'list_network_publication_metadata', lambda *a, **k: pytest.fail('closed network discovery'))
    app.run()
    button(app, 'Add Layer').click().run()
    app.session_state['is_network_locked'] = True
    app.run()
    button(app, 'Layer view').click().run()
    assert not app.exception and button(app, 'Add Layer').disabled
    assert all(not t.disabled for t in app.toggle if t.label in ('Sequence diagram view', 'Static chart'))


def test_simulation_entry_opens_popup_without_page_links(app):
    entry = FragmentAppTest.from_file(INTERFACE.parents[2] / 'sim_entry.py', default_timeout=60).run()
    assert not entry.exception
    assert not entry.get("page_link")
    assert len([b for b in entry.button if b.label == 'Project & artefacts']) == 1
    button(entry, 'Project & artefacts').click().run()
    assert not entry.exception and entry.session_state[popup.OPEN_KEY]
    assert button(entry, '+ New project')


def test_unavailable_run_status_blocks_add_and_project_mutations(app):
    import os
    app.run()
    project = app.session_state['active_simulation_project_id']
    pointer = Path(os.environ['SIMULATION_ARTIFACT_RUNTIME_ROOT']) / 'simulation_headless' / project / 'runtime' / 'active_run.json'
    pointer.parent.mkdir(parents=True)
    pointer.write_text('invalid fixture pointer')
    app.run()
    assert not app.exception and button(app, 'Add Layer').disabled
    button(app, 'Project & artefacts').click().run()
    assert not app.exception
    assert button(app, '+ New project').disabled
    assert button(app, 'Rename project').disabled
    assert app.selectbox(key='simulation_project_selector').disabled


def test_toolbar_add_uses_existing_rollback(app, monkeypatch):
    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
    from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot
    app.run()
    button(app, 'Add Layer').click().run()
    before = canonical_toolbox_snapshot(app.session_state['interface_plotly_topology_state'])
    original = pte.add_layer
    def fail_after_mutation(state, *args, **kwargs):
        original(state, *args, **kwargs)
        raise ValueError('fixture topology mutation failure')
    monkeypatch.setattr(pte, 'add_layer', fail_after_mutation)
    button(app, 'Add Layer').click().run()
    assert not app.exception
    assert canonical_toolbox_snapshot(app.session_state['interface_plotly_topology_state']) == before
    assert len(app.session_state['layer_']) == 1


def test_artifact_metadata_and_delete_confirmation_stay_in_popup(app):
    from tests.test_dashboard_project_integration import repository, layers_snapshot
    app.run()
    button(app, 'Add Layer').click().run()
    before = layers_snapshot(app)
    button(app, 'Project & artefacts').click().run()
    button(app, 'Save').click().run()
    project = app.session_state['active_simulation_project_id']
    record = repository().discover(project).records[0]
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    button(app, 'Rename').click().run()
    app.text_input(key=f'rename_artifact_name_{record.artifact_id}').set_value('Renamed artifact')
    button(app, 'Save').click().run()
    assert not app.exception
    assert repository().discover(project).records[0].name == 'Renamed artifact'
    button(app, 'Delete').click().run()
    assert app.session_state[popup.VIEW_KEY][0] == '_delete_artifact_dialog'
    button(app, 'Cancel').click().run()
    assert len(repository().discover(project).records) == 1
    button(app, 'Delete').click().run()
    button(app, 'Delete').click().run()
    assert not app.exception and not repository().discover(project).records
    assert layers_snapshot(app) == before
    button(app, 'Delete project').click().run()
    assert button(app, 'Delete project').disabled
    button(app, 'Cancel').click().run()
    assert not app.exception and app.session_state[popup.OPEN_KEY]
