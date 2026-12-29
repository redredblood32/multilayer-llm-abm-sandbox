"""Mounted project/artifact journeys in Preview, with temporary storage.

Uses the real production page through its opt-in Preview route, isolated
artifact/project storage and no dispatch or network. Older journeys pin the
presentation-only open-state key directly; the ``toggle_project_panel``
journeys send the expander's widget value exactly as a browser click does, so
they exercise the callback, the named fragment and its refresh safeguards.
"""
from contextlib import contextmanager
import os
import re
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from simulation_artifacts import repository as repository_module
from simulation_engine.interface_designs import project_workspace_view as pwv
from tests.fragment_app_test import FragmentAppTest
from simulation_engine.interface_designs import project_popup as popup
from simulation_engine.headless import SimulationRunState, SimulationRunView
from tests.test_dashboard_topology_integration import button, preview
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot

INTERFACE = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


def layers_snapshot(app):
    # Restore reconstructs native layer/node objects (identity is not equality).
    # Compare every layer field and node/edge payload via the existing parity
    # projection instead of comparing class instances across runpy loads.
    return canonical_toolbox_snapshot(app.session_state['interface_plotly_topology_state'])['layers']


def repository() -> repository_module.ArtifactRepository:
    return repository_module.ArtifactRepository(
        Path(os.environ["SIMULATION_ARTIFACT_RUNTIME_ROOT"])
    )


def open_project_panel(app):
    button(app, 'Project & artefacts').click().run()
    assert not app.exception


@pytest.fixture
def fresh_app(tmp_path, monkeypatch):
    """An unrun app against empty temporary project/artifact stores."""

    monkeypatch.setenv("PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv(
        "SIMULATION_ARTIFACT_RUNTIME_ROOT", str(tmp_path / "artifacts")
    )
    return FragmentAppTest.from_file(INTERFACE, default_timeout=30)


def test_closed_expander_before_active_project_initializes_default_session(
    fresh_app,
):
    app = fresh_app
    # A brand-new Preview session whose display was never opened: the missing
    # default project must be initialized before the lazy status read instead
    # of the session failing closed as an active run.
    app.session_state["simulation_dashboard_layout"] = "Preview"
    app.session_state[pwv.EXPANDER_OPEN_KEY] = False
    app = app.run()
    assert not app.exception
    assert app.session_state["active_simulation_project_id"]
    assert app.session_state["simulation_headless_project_active"] is False
    runtime_root = Path(os.environ["SIMULATION_ARTIFACT_RUNTIME_ROOT"])
    projects = repository_module.ArtifactRepository(runtime_root).list_projects()
    assert [project.name for project in projects] == ["Untitled Project"]

    # Opening the display mounts the manager against the same identity.
    toggle_project_panel(app, True)
    assert not app.exception
    assert (
        app.session_state["active_simulation_project_id"]
        == projects[0].project_id
    )
    assert app.session_state["simulation_project_selector"] == projects[0].project_id


def test_original_layout_keeps_manager_eager_and_restores_artifacts(
    fresh_app, monkeypatch
):
    fresh_app.session_state["_simulation_dashboard_layout_override"] = "Original"
    app = fresh_app.run()
    assert not app.exception
    # Original keeps the always-mounted manager: project discovery ran on the
    # first run without any expander display bookkeeping.
    assert pwv.EXPANDER_OPEN_KEY not in app.session_state
    project_id = app.session_state["active_simulation_project_id"]

    loads = []
    original_load = repository_module.ArtifactRepository.load

    def counting_load(self, artifact_id):
        loads.append(artifact_id)
        return original_load(self, artifact_id)

    monkeypatch.setattr(
        repository_module.ArtifactRepository, "load", counting_load
    )

    button(app, "Add Layer").click().run()
    assert not app.exception
    saved_layers = deepcopy(layers_snapshot(app))
    assert saved_layers

    button(app, "Save").click().run()
    assert not app.exception
    assert app.session_state["last_saved_artifact_path"]
    catalog = repository().discover(project_id)
    assert len(catalog.records) == 1

    button(app, "Add Layer").click().run()
    assert layers_snapshot(app) != saved_layers

    app.selectbox(key="artifact_catalog_selector").set_value(
        catalog.records[0].artifact_id
    ).run()
    assert not app.exception
    button(app, "Load artifact").click().run()
    assert not app.exception
    # The deferred restore was consumed exactly once, before widgets.
    assert "pending_simulation_artifact_load" not in app.session_state
    assert layers_snapshot(app) == saved_layers
    assert (
        app.session_state["last_loaded_artifact_id"]
        == catalog.records[0].artifact_id
    )
    assert loads == [catalog.records[0].artifact_id]

    app.run()
    assert not app.exception
    assert loads == [catalog.records[0].artifact_id]
    assert layers_snapshot(app) == saved_layers


def test_closed_project_expander_performs_no_catalog_discovery(preview, monkeypatch):
    app, _ = preview
    discoveries, listings = [], []
    original_discover = repository_module.ArtifactRepository.discover
    original_cached = repository_module.ArtifactRepository.list_metadata
    original_list = repository_module.ArtifactRepository.list_projects

    def counting_discover(self, project_id):
        discoveries.append(project_id)
        return original_discover(self, project_id)

    def counting_list(self):
        listings.append(1)
        return original_list(self)

    def counting_cached(self, project_id, **kwargs):
        discoveries.append(project_id)
        return original_cached(self, project_id, **kwargs)

    monkeypatch.setattr(
        repository_module.ArtifactRepository, "discover", counting_discover
    )
    monkeypatch.setattr(
        repository_module.ArtifactRepository, "list_projects", counting_list
    )
    monkeypatch.setattr(
        repository_module.ArtifactRepository, "list_metadata", counting_cached
    )

    app.run()
    assert not app.exception
    # A full page render resolves the active project name once in the toolbar.
    assert discoveries == [] and listings == [1]
    # Run-active gating stayed synchronized without mounting the manager.
    assert app.session_state[pwv.WORKER_ACTIVE_KEY] is False

    open_project_panel(app)
    assert len(discoveries) >= 1
    assert len(listings) >= 1
    # Re-collapse the display: discovery work stops again while the worker
    # status keeps syncing.
    toggle_project_panel(app, False)
    count_discoveries, count_listings = len(discoveries), len(listings)
    app.run()
    assert not app.exception
    assert len(discoveries) == count_discoveries
    assert len(listings) == count_listings + 1
    assert app.session_state[pwv.WORKER_ACTIVE_KEY] is False


def test_preview_project_switch_is_consumed_once_and_replaces_workspace(preview):
    app, _ = preview
    created = repository().create_project("Second project")
    open_project_panel(app)
    assert deepcopy(app.session_state["layer_"])

    app.selectbox(key="simulation_project_selector").set_value(
        created.project_id
    ).run()
    assert not app.exception
    assert app.session_state["active_simulation_project_id"] == created.project_id
    assert app.session_state["simulation_project_selector"] == created.project_id
    # The queued intent was consumed exactly once by the bootstrap.
    assert "pending_simulation_project_switch" not in app.session_state
    # Project-owned workspace state was replaced, not preserved.
    assert app.session_state["layer_"] == []
    assert app.session_state["is_network_locked"] is False
    # Preview bookkeeping followed the new generation without touching the
    # layout choice or the restored/managed defaults.
    assert app.session_state["simulation_dashboard_layout"] == "Preview"
    generation = app.session_state["_dashboard_draft_generation"]
    assert generation == (created.project_id, app.session_state["active_run_id"])
    for key in (
        "_simulation_configuration_action",
        "_simulation_configuration_refresh_requested",
    ):
        assert key not in app.session_state

    # A further run performs no second switch and queues nothing.
    app.run()
    assert not app.exception
    assert app.session_state["active_simulation_project_id"] == created.project_id
    assert "pending_simulation_project_switch" not in app.session_state


def test_preview_artifact_roundtrip_is_deferred_and_consumed_exactly_once(
    preview, monkeypatch
):
    from tests.test_project_popup_rerun_ownership import dismiss
    app, _ = preview
    loads = []
    original_load = repository_module.ArtifactRepository.load

    def counting_load(self, artifact_id):
        loads.append(artifact_id)
        return original_load(self, artifact_id)

    monkeypatch.setattr(repository_module.ArtifactRepository, "load", counting_load)

    project_id = app.session_state["active_simulation_project_id"]
    open_project_panel(app)
    saved_layers = deepcopy(layers_snapshot(app))
    button(app, "Save").click().run()
    assert not app.exception
    assert app.session_state["last_saved_artifact_path"]
    catalog = repository().discover(project_id)
    assert len(catalog.records) == 1
    artifact_id = catalog.records[0].artifact_id
    source_run_id = catalog.records[0].source_run_id

    # Mutate the workspace so the restore must replace it back.
    dismiss(app)
    button(app, "Add Layer").click().run()
    open_project_panel(app)
    assert layers_snapshot(app) != saved_layers

    app.selectbox(key="artifact_catalog_selector").set_value(artifact_id).run()
    assert not app.exception
    loads_before = len(loads)
    button(app, "Load artifact").click().run()
    assert not app.exception
    # The deferred restore was consumed before widgets on the follow-up run.
    assert "pending_simulation_artifact_load" not in app.session_state
    assert app.session_state["last_loaded_artifact_id"] == artifact_id
    assert layers_snapshot(app) == saved_layers
    assert app.session_state["restored_artifact_source_run_id"] == source_run_id
    assert loads[loads_before:] == [artifact_id]
    assert app.session_state["_dashboard_draft_generation"] == (
        project_id,
        app.session_state["active_run_id"],
    )

    # A further run neither reloads nor reapplies the restore.
    app.run()
    assert not app.exception
    assert loads[loads_before:] == [artifact_id]
    assert layers_snapshot(app) == saved_layers
    assert app.session_state["last_loaded_artifact_id"] == artifact_id


def test_preview_project_switch_clears_retained_drafts_but_not_managed_values(
    preview,
):
    app, _ = preview
    active_repository = repository()
    created = active_repository.create_project("Second project")
    project_id = app.session_state["active_simulation_project_id"]
    open_project_panel(app)
    button(app, "Save").click().run()
    assert not app.exception
    catalog = active_repository.discover(project_id)
    # The catalog selection is a preview-retained, non-managed draft key.
    app.selectbox(key="artifact_catalog_selector").set_value(
        catalog.records[0].artifact_id
    ).run()
    assert app.session_state["artifact_catalog_selector"] == catalog.records[0].artifact_id

    app.selectbox(key="simulation_project_selector").set_value(
        created.project_id
    ).run()
    assert not app.exception
    # The retained UI-only selection did not survive the project replacement…
    assert app.session_state.filtered_state.get("artifact_catalog_selector") is None
    # …while canonical project state was replaced and stayed distinct from
    # preview bookkeeping.
    assert app.session_state["layer_"] == []
    assert app.session_state["active_simulation_project_id"] == created.project_id
    assert app.session_state["_dashboard_draft_generation"][0] == created.project_id
    assert "pending_simulation_project_switch" not in app.session_state


# --- Browser-path toggles through the named Preview project fragment -------

INTERFACE_FILE = "interface_v0.0004_1.py"
EXPENSIVE_PATHS = {
    (INTERFACE_FILE, "<module>"): "full_app_runs",
    ("dashboard_preview.py", "render_preview"): "parent_workspace_renders",
    (INTERFACE_FILE, "_render_topology_toolbox_card"): "toolbox_renders",
    (INTERFACE_FILE, "_render_topology_architecture_card"): "architecture_renders",
    (INTERFACE_FILE, "_render_preview_element_hierarchy_card"): "elements_renders",
    ("cross_layer_plotly_editor.py", "build_topology_figure"): "chart_builds",
    ("cross_layer_plotly_editor.py", "build_camera_persistent_plotly_html"): "chart_html_builds",
    ("cross_layer_plotly_editor.py", "normalize_topology_editor_state"): "topology_normalizations",
    (INTERFACE_FILE, "_commit_plotly_topology_to_interface_state"): "structural_commits",
    ("artifact_adapter.py", "clear_project_workspace"): "project_switches",
}
PANEL_PATHS = {
    ("project_popup.py", "render_host"): "project_panel_runs",
    (INTERFACE_FILE, "_render_simulation_project_manager"): "manager_renders",
    ("repository.py", "discover"): "artifact_discoveries",
    ("repository.py", "list_metadata"): "artifact_discoveries",
    ("repository.py", "list_projects"): "project_listings",
}


@contextmanager
def count_calls(targets=None):
    """Count calls by (file basename, function) without patching the page."""

    targets = targets or {**EXPENSIVE_PATHS, **PANEL_PATHS}
    counts = dict.fromkeys(targets.values(), 0)
    tool = sys.monitoring.PROFILER_ID
    events = sys.monitoring.events

    def on_start(code, offset):
        name = targets.get((os.path.basename(code.co_filename), code.co_name))
        if name is None:
            return sys.monitoring.DISABLE
        counts[name] += 1
        return None

    sys.monitoring.use_tool_id(tool, "project_expander_test")
    sys.monitoring.register_callback(tool, events.PY_START, on_start)
    sys.monitoring.set_events(tool, events.PY_START)
    try:
        yield counts
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, events.PY_START, None)
        sys.monitoring.free_tool_id(tool)
        sys.monitoring.restart_events()


def project_expander(app):
    return next(item for item in app.expander if item.label == pwv.EXPANDER_LABEL)


def toggle_project_panel(app, expanded: bool):
    """Open or dismiss the native Project & artefacts dialog."""
    from tests.test_project_popup_rerun_ownership import dismiss
    if expanded:
        if not app.session_state.filtered_state.get(popup.OPEN_KEY, False):
            open_project_panel(app)
    elif app.session_state.filtered_state.get(popup.OPEN_KEY, False):
        dismiss(app)
    assert not app.exception, app.exception
    assert app.session_state.filtered_state.get(popup.OPEN_KEY, False) is expanded
    return app


def surviving_state(app):
    """Everything a toggle must leave alone (panel-owned keys excluded)."""

    from tests.test_project_popup_rerun_ownership import POPUP_OWNED
    panel_owned = {
        "delete_saved_artifact_btn", "load_project_network_btn", "load_saved_artifact_btn",
        "refresh_project_networks_btn", "refresh_saved_checkpoints_btn",
        "rename_saved_artifact_btn", "save_artifact_btn",
        pwv.EXPANDER_OPEN_KEY, pwv.EXPANDER_WIDGET_KEY,
        "simulation_project_selector", "artifact_catalog_selector",
        "project_network_selector",
        pwv.SUMMARY_CACHE_KEY, pwv.PANEL_REFRESH_REQUEST_KEY,
        pwv.PUBLICATION_CACHE_KEY, pwv.PUBLICATION_REFRESH_REQUEST_KEY,
    }
    snapshot = {}
    for key, value in app.session_state.filtered_state.items():
        if key in panel_owned or POPUP_OWNED.match(str(key)):
            continue
        try:
            copied = deepcopy(value)
            comparable = copied == value
        except Exception:
            comparable = False
        # Objects without value equality compare by address-free repr.
        snapshot[key] = copied if comparable else re.sub(r" at 0x[0-9a-f]+", "", repr(value))
    snapshot["layers"] = layers_snapshot(app)
    return snapshot


def run_view(project_id, status):
    return SimulationRunView(state=SimulationRunState(
        attempt_id="test_attempt", project_id=project_id, run_id="test_run",
        worker_instance_id="test_worker", input_fingerprint="test_fingerprint",
        revision=1, status=status, phase=status, committed_sequence=0,
        created_at="2026-10-27T00:00:00+00:00", updated_at="2026-10-27T00:00:00+00:00",
    ))


@pytest.fixture
def page_namespace(monkeypatch):
    """The production page globals a fragment-only rerun will execute with.

    A fragment rerun reuses the functions registered by the last full run, so
    patching ``simulation_engine.headless`` alone reaches only full runs.
    """

    latest = {}
    host = popup.render_host

    def capture(render_manager, **kwargs):
        latest["globals"] = render_manager.__globals__
        return host(render_manager, **kwargs)

    monkeypatch.setattr(popup, "render_host", capture)
    return latest


@contextmanager
def simulation_status(namespace, project_id, status=None, *, error=None):
    """Patch the detached run store: idle, a run status, or a failed read."""

    view = None if status is None else run_view(project_id, status)
    attempt = None if status is None and not error else "test_attempt"
    stubs = {
        "read_active_simulation_attempt_id": lambda root, project: attempt,
        "read_simulation_run_view": (
            lambda *a, **k: (_ for _ in ()).throw(error)
        ) if error else (lambda *a, **k: view),
    }
    with patch.multiple("simulation_engine.headless", **stubs), \
            patch.dict(namespace["globals"], stubs):
        yield


def assert_fragment_only(counts, *, panel_runs=1):
    expensive = {name: counts[name] for name in EXPENSIVE_PATHS.values()}
    assert expensive == dict.fromkeys(expensive, 0), expensive
    assert counts["project_panel_runs"] == panel_runs


def test_real_toggle_reruns_only_the_project_fragment(preview):
    app, chart_calls = preview
    app.run()
    assert pwv.EXPANDER_OPEN_KEY not in app.session_state.filtered_state
    charts = len(chart_calls)

    with count_calls() as counts:
        toggle_project_panel(app, True)
    assert_fragment_only(counts)
    assert counts["manager_renders"] == 1
    assert counts["artifact_discoveries"] == 1
    assert app.selectbox(key="simulation_project_selector")

    with count_calls() as counts:
        toggle_project_panel(app, False)
    assert_fragment_only(counts)
    # Closing stops discovery and every project widget.
    assert counts["manager_renders"] == counts["artifact_discoveries"] == 0
    assert counts["project_listings"] == 0
    assert not [item for item in app.selectbox if item.key == "simulation_project_selector"]
    assert len(chart_calls) == charts


def test_toggles_preserve_workspace_state_and_reopen_shows_fresh_catalog(preview):
    app, chart_calls = preview
    state = app.session_state["interface_plotly_topology_state"]
    app.session_state["element_settings_selected_element_id"] = sorted(state.agent_descriptors)[0]
    app.session_state["preview_element_hierarchy_expanded"] = {"layer-id:2"}
    app.run()
    # An unsaved Toolbox staging draft (not committed to the topology).
    app.multiselect(key="interface_plotly_topology_edge_sources").set_value(
        [sorted(state.agent_descriptors)[0]]
    ).run()
    before = surviving_state(app)
    charts = len(chart_calls)

    toggle_project_panel(app, True)
    project_id = app.session_state["active_simulation_project_id"]
    assert len(app.selectbox(key="simulation_project_selector").options) == 1
    toggle_project_panel(app, False)

    # Out-of-band changes while collapsed appear on the next open.
    repository().create_project("Created elsewhere")
    for _ in range(3):
        toggle_project_panel(app, True)
        toggle_project_panel(app, False)
    toggle_project_panel(app, True)
    assert len(app.selectbox(key="simulation_project_selector").options) == 2
    assert app.session_state["active_simulation_project_id"] == project_id
    toggle_project_panel(app, False)
    assert surviving_state(app) == before
    assert len(chart_calls) == charts


def test_network_lock_is_read_fresh_by_each_fragment_run(preview, monkeypatch):
    app, _ = preview
    from simulation_engine.shared import pre_simulation_project_reader as reader

    publication = SimpleNamespace(project_id="pub", option_label="Published", )
    catalog = SimpleNamespace(
        publications=[publication], issues=[], project_root=Path("/nonexistent"),
    )
    monkeypatch.setattr(reader, "discover_network_publications", lambda: catalog)
    # Preview lists through the cached reader route.
    monkeypatch.setattr(
        reader, "list_network_publication_metadata", lambda **kwargs: catalog
    )
    app.run()
    toggle_project_panel(app, True)
    assert app.selectbox(key="project_network_selector").disabled is False
    toggle_project_panel(app, False)
    # The lock changes outside the panel; the next fragment-only run sees it.
    app.session_state["is_network_locked"] = True
    with count_calls() as counts:
        toggle_project_panel(app, True)
    assert counts["full_app_runs"] == 0
    assert app.selectbox(key="project_network_selector").disabled is True
    assert app.session_state["is_network_locked"] is True


def test_selector_switch_from_fragment_is_consumed_exactly_once(preview):
    app, _ = preview
    created = repository().create_project("Second project")
    app.run()
    toggle_project_panel(app, True)
    with count_calls() as counts:
        app.selectbox(key="simulation_project_selector").set_value(
            created.project_id
        ).run()
    assert not app.exception
    assert counts["project_switches"] == 1
    assert counts["full_app_runs"] == 1
    assert app.session_state["active_simulation_project_id"] == created.project_id
    assert "pending_simulation_project_switch" not in app.session_state
    assert app.session_state["layer_"] == []
    # The popup closes on project replacement. Later toggles stay local.
    assert not app.session_state.filtered_state.get(popup.OPEN_KEY)
    with count_calls() as counts:
        toggle_project_panel(app, True)
        toggle_project_panel(app, False)
    assert_fragment_only(counts, panel_runs=2)


@pytest.mark.parametrize("intent", ["switch", "artifact"])
def test_pending_intent_reaching_the_fragment_is_promoted_once(preview, intent):
    app, _ = preview
    project_id = app.session_state["active_simulation_project_id"]
    toggle_project_panel(app, True)
    button(app, "Save").click().run()
    assert not app.exception
    record = repository().discover(project_id).records[0]
    saved_layers = deepcopy(layers_snapshot(app))
    button(app, "Add Layer").click().run()
    created = repository().create_project("Second project")
    app.run()
    toggle_project_panel(app, False)
    # Queue the intent outside the bootstrap, as a fragment callback would.
    if intent == "switch":
        app.session_state["pending_simulation_project_switch"] = created.project_id
    else:
        app.session_state["pending_simulation_artifact_load"] = {
            "project_id": project_id, "artifact": repository().load(record.artifact_id),
        }
    with count_calls() as counts:
        open_project_panel(app)
    # Loading an artifact dismisses the popup. Switching retains the manager.
    assert counts["full_app_runs"] == 1
    assert counts["manager_renders"] == (1 if intent == "switch" else 0)
    for key in ("pending_simulation_project_switch", "pending_simulation_artifact_load"):
        assert key not in app.session_state.filtered_state
    if intent == "switch":
        assert counts["project_switches"] == 1
        assert app.session_state["active_simulation_project_id"] == created.project_id
    else:
        assert counts["project_switches"] == 0
        assert app.session_state["last_loaded_artifact_id"] == record.artifact_id
        assert layers_snapshot(app) == saved_layers
    with count_calls() as counts:
        toggle_project_panel(app, intent == "artifact")
    assert_fragment_only(counts)


def test_load_artifact_from_fragment_is_consumed_exactly_once(preview, monkeypatch):
    from tests.test_project_popup_rerun_ownership import dismiss
    app, _ = preview
    loads = []
    original_load = repository_module.ArtifactRepository.load
    monkeypatch.setattr(
        repository_module.ArtifactRepository, "load",
        lambda self, artifact_id: loads.append(artifact_id) or original_load(self, artifact_id),
    )
    project_id = app.session_state["active_simulation_project_id"]
    open_project_panel(app)
    saved_layers = deepcopy(layers_snapshot(app))
    button(app, "Save").click().run()
    record = repository().discover(project_id).records[0]
    dismiss(app)
    button(app, "Add Layer").click().run()
    open_project_panel(app)
    app.selectbox(key="artifact_catalog_selector").set_value(record.artifact_id).run()
    with count_calls() as counts:
        button(app, "Load artifact").click().run()
    assert not app.exception
    assert counts["full_app_runs"] == 1
    assert loads == [record.artifact_id]
    assert "pending_simulation_artifact_load" not in app.session_state
    assert layers_snapshot(app) == saved_layers
    app.run()
    assert loads == [record.artifact_id]


DIALOG_OWNERS = {
    (INTERFACE_FILE, name): name
    for name in (
        "_create_simulation_project_dialog",
        "_rename_simulation_project_dialog",
        "_delete_simulation_project_dialog",
        "_rename_artifact_dialog",
        "_delete_artifact_dialog",
    )
}


def open_dialog(app, item):
    """The popup displays action forms in-place under one dialog owner."""
    from tests.test_project_popup_rerun_ownership import dialog_ids
    with count_calls({**DIALOG_OWNERS, **EXPENSIVE_PATHS, **PANEL_PATHS}) as counts:
        item.click().run()
    assert not app.exception and len(dialog_ids(app)) == 1
    button(app, "Back to project").click().run()
    assert not app.exception
    return counts


def test_project_and_artifact_dialogs_open_from_the_fragment(preview):
    app, _ = preview
    project_id = app.session_state["active_simulation_project_id"]
    button(app, "Add Layer").click().run()
    toggle_project_panel(app, True)
    app.button(key="save_artifact_btn").click().run()
    record = repository().discover(project_id).records[0]

    for label, owner in (
        ("+ New project", "_create_simulation_project_dialog"),
        ("Rename project", "_rename_simulation_project_dialog"),
        ("Delete project", "_delete_simulation_project_dialog"),
    ):
        counts = open_dialog(app, button(app, label))
        assert counts[owner] == 1, label
        assert counts["full_app_runs"] == 0 and counts["project_panel_runs"] == 0, label
        assert app.session_state[popup.OPEN_KEY] is True

    for key, owner in (
        ("rename_saved_artifact_btn", "_rename_artifact_dialog"),
        ("delete_saved_artifact_btn", "_delete_artifact_dialog"),
    ):
        app.selectbox(key="artifact_catalog_selector").set_value(record.artifact_id).run()
        counts = open_dialog(app, app.button(key=key))
        assert counts[owner] == 1, key
        assert counts["full_app_runs"] == 0, key
    # Opening dialogs changed nothing durable.
    assert [p.project_id for p in repository().list_projects()] == [project_id]
    assert record.path.exists()


def test_run_status_transitions_refresh_restrictions_without_loops(preview, page_namespace):
    app, _ = preview
    project_id = app.session_state["active_simulation_project_id"]
    app.run()
    lock = lambda: next(item for item in app.button if item.label in {"Lock", "Unlock"})  # noqa: E731
    assert app.session_state[pwv.WORKER_ACTIVE_KEY] is False
    assert lock().disabled is False

    transitions = [
        ("running", {}, True),        # run became active
        ("running", {}, True),        # still active: settles
        (None, {"error": RuntimeError("store unavailable")}, True),  # read failure, already gated
        (None, {"error": RuntimeError("store unavailable")}, True),
        ("completed", {}, False),     # finished
        ("failed", {}, False),        # terminal failure: stays idle
    ]
    previous = False
    for index, (status, kwargs, active) in enumerate(transitions):
        # Opening refreshes the manager. Closing only hides the dialog.
        toggle_project_panel(app, False)
        with simulation_status(page_namespace, project_id, status, **kwargs), \
                count_calls() as counts:
            toggle_project_panel(app, True)
        assert app.session_state[pwv.WORKER_ACTIVE_KEY] is active, (status, kwargs)
        # Exactly one full refresh when restrictions change, none otherwise.
        assert counts["full_app_runs"] == (1 if active != previous else 0), (index, counts)
        assert counts["project_panel_runs"] == (2 if active != previous else 1), (index, counts)
        assert lock().disabled is active
        if app.session_state.filtered_state.get(popup.OPEN_KEY):
            assert app.selectbox(key="simulation_project_selector").disabled is active
        previous = active


def test_idle_session_failed_status_read_gates_once(preview, page_namespace):
    app, _ = preview
    project_id = app.session_state["active_simulation_project_id"]
    app.run()
    error = RuntimeError("unreadable")
    with simulation_status(page_namespace, project_id, error=error), \
            count_calls() as counts:
        toggle_project_panel(app, True)
        assert counts["full_app_runs"] == 1
        assert app.session_state[pwv.WORKER_ACTIVE_KEY] is True
        assert app.button(key="retry_project_simulation_status")
        assert app.selectbox(key="simulation_project_selector").disabled is True
        toggle_project_panel(app, False)
        toggle_project_panel(app, True)
    # Restrictions were already applied: no further refresh, no loop.
    assert counts["full_app_runs"] == 1
    assert counts["project_panel_runs"] == 4


def test_unsupported_expander_api_still_allows_preview_popup(preview, monkeypatch):
    app, _ = preview
    monkeypatch.setattr(pwv, "expander_supports_lazy_mount", lambda: False)
    with count_calls() as counts:
        app.run()
    assert not app.exception
    # The Preview popup does not depend on the legacy expander API.
    assert counts["manager_renders"] == 0
    toggle_project_panel(app, True)
    assert app.selectbox(key="simulation_project_selector")
    assert not any(e.label == pwv.EXPANDER_LABEL for e in app.expander)


def test_original_layout_never_routes_through_the_preview_fragment(fresh_app):
    fresh_app.session_state["_simulation_dashboard_layout_override"] = "Original"
    with count_calls() as counts:
        app = fresh_app.run()
    assert not app.exception
    assert counts["project_panel_runs"] == 0
    assert counts["manager_renders"] == 1
    assert not project_expander(app).proto.id  # keyless, always mounted
    assert pwv.EXPANDER_OPEN_KEY not in app.session_state.filtered_state
