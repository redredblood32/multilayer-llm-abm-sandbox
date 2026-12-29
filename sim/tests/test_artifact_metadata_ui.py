"""Focused metadata controls on production pages, using isolated AppTest stores."""
from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from simulation_artifacts import ArtifactRepository
from simulation_engine.interface_designs import project_workspace_view as view
from simulation_engine.shared import pre_simulation_project_reader as reader
from tests.test_dashboard_topology_integration import preview, button  # noqa: F401
from tests.test_dashboard_project_integration import (  # noqa: F401
    repository, toggle_project_panel, layers_snapshot, page_namespace, count_calls,
)
from tests.test_network_publication_discovery_preview import published, root
from tests.test_pre_simulation_project_reader import _make_project, _republish


@pytest.fixture(autouse=True)
def no_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("SIMULATION_CONTINUATION_STORE_ROOT", str(tmp_path / "continuation"))
    monkeypatch.setattr("simulation_engine.headless.start_simulation_run", lambda *_a, **_k: pytest.fail("No run may start"))


@pytest.mark.parametrize("layout", ["Preview", "Original"])
def test_both_layouts_browse_legacy_metadata_and_refresh_without_payload_reads(preview, monkeypatch, layout):
    app, _ = preview
    toggle_project_panel(app, True)
    button(app, "Save").click().run()
    repo = repository()
    project = app.session_state[view.ACTIVE_PROJECT_KEY]
    record = repo.discover(project).records[0]
    catalog = json.loads(repo.catalog_path.read_text())
    catalog["artifacts"][record.artifact_id].pop("display_metadata")
    repo.catalog_path.write_text(json.dumps(catalog))
    toggle_project_panel(app, False)
    published(app, 1)
    record.path.write_text("corrupt")
    original_json = reader.load_json
    def metadata_only(path, **kwargs):
        assert "output" not in path.parts, f"browsing read output: {path}"
        return original_json(path, **kwargs)
    monkeypatch.setattr(reader, "load_json", metadata_only)
    monkeypatch.setattr(ArtifactRepository, "_read_payload", lambda *_a: pytest.fail("browsing opened a checkpoint"))
    if layout == "Original":
        app.session_state['_simulation_dashboard_layout_override'] = 'Original'
        app.run()
    else:
        app.run()
    app.selectbox(key="artifact_catalog_selector").set_value(record.artifact_id).run()
    app.button(key="refresh_saved_checkpoints_btn").click().run()
    app.button(key="refresh_project_networks_btn").click().run()
    assert not app.exception
    assert any("Unknown status" in label for label in app.selectbox(key="artifact_catalog_selector").options)
    assert not any("vNone" in caption.value for caption in app.caption)
    assert not any("metadata issues" in caption.value for caption in app.caption)
    assert not any(e.label == "Review checkpoint metadata issues" for e in app.expander)


@pytest.mark.parametrize("layout", ["Preview", "Original"])
def test_displayed_publication_token_requires_second_click_after_republish(preview, layout):
    app, _ = preview
    published(app, 1)
    if layout == "Original":
        app.session_state['_simulation_dashboard_layout_override'] = 'Original'
        app.run()
    app.selectbox(key="project_network_selector").set_value("1").run()
    before = deepcopy(layers_snapshot(app))
    publication_path = root() / "project_1/network_builder_1/publication.json"
    publication = json.loads(publication_path.read_text())
    publication["revision"] += 1
    _republish(root() / "project_1", publication)
    original = reader.load_json
    outputs = []
    def counted(path, **kwargs):
        if "output" in path.parts:
            outputs.append(path)
        return original(path, **kwargs)
    with patch.object(reader, "load_json", counted):
        app.button(key="load_project_network_btn").click().run()
    assert not app.exception and not outputs
    assert layers_snapshot(app) == before
    assert any("could not be loaded" in item.value for item in app.error)
    assert app.session_state[view.PUBLICATION_SELECTION_TOKEN_KEY]["revision"] == 2
    app.button(key="load_project_network_btn").click().run()
    assert not app.exception
    assert app.session_state["loaded_project_network_source"]["revision"] == 2


def test_import_finalizer_failure_restores_topology_drafts_and_receipt_maps(preview, monkeypatch):
    from simulation_engine.interface_designs import project_network_loader as loader
    replace = loader.replace_project_network_session
    finalizations = []

    def inject(*args, **kwargs):
        finalize = kwargs["finalize"]
        def fail_after_finalization():
            finalize()
            finalizations.append(True)
            raise ValueError("injected finalization failure")
        kwargs["finalize"] = fail_after_finalization
        return replace(*args, **kwargs)

    # The popup defers the import to a fresh page run. Patch the imported
    # module before opening it rather than patching a previous page's globals.
    monkeypatch.setattr(loader, "replace_project_network_session", inject)
    app, _ = preview
    published(app, 1)
    app.selectbox(key="project_network_selector").set_value("1").run()
    old_id = str(app.session_state["layer_"][0].nodes[0].id)
    receipt = {old_id: {"receipt": "original"}}
    drafts = {old_id: {"label": "Keep draft"}}
    app.session_state["element_settings_save_receipts"] = deepcopy(receipt)
    app.session_state["element_identity_drafts"] = deepcopy(drafts)
    before = deepcopy(layers_snapshot(app))
    app.button(key="load_project_network_btn").click().run()
    assert finalizations == [True]
    assert not app.exception
    assert any("could not be loaded" in item.value for item in app.error)
    assert layers_snapshot(app) == before
    assert app.session_state["element_settings_save_receipts"] == receipt
    assert app.session_state["element_identity_drafts"] == drafts
    assert "loaded_project_network_source" not in app.session_state.filtered_state


def test_missing_workspace_token_api_shows_restart_guidance(preview, monkeypatch):
    app, _ = preview
    monkeypatch.setattr(view, "publication_selection_token", None)
    toggle_project_panel(app, True)
    assert not app.exception
    assert any("Restart" in item.value for item in app.warning)
