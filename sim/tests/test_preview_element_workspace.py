"""Preview element hierarchy and full-width design window tests.

Covers the pure hierarchy projection, the disposable runtime-draft
staging (which never touches canonical payloads), the window open/close
and stale-target lifecycle, the one-editor presentation seams, and the
Preview-only row-click/canvas-selection wiring on the real interface
page. AppTest runs patch the dialog itself (Streamlit's test harness
cannot render dialogs); no provider, network or dispatch is involved.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

import pytest

from streamlit.testing.v1 import AppTest

from tests.fragment_app_test import FragmentAppTest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import dashboard_preview
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV
from tests.test_element_setup_fragment_parity import INTERFACE_PATH


AGENT_RUNTIME_FIELDS = (
    "memory_summarize",
    "memory_token_limit",
    "self_termination_access",
    "abm_snapshot_access",
)
RUNTIME_DEFAULTS = {
    "memory_summarize": True,
    "memory_token_limit": 65000,
    "self_termination_access": False,
    "abm_snapshot_access": "personal",
    "element_active": True,
}


def _function_node(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _source_of(name: str) -> str:
    module = ast.parse(INTERFACE_PATH.read_text(encoding="utf-8"))
    return ast.get_source_segment(
        INTERFACE_PATH.read_text(encoding="utf-8"),
        _function_node(module, name),
    ) or ""



# ---------------------------------------------------------------------------
# Pure hierarchy projection
# ---------------------------------------------------------------------------


def _sample_layers() -> list[dict]:
    return [
        {
            "layer_idx": 0,
            "layer_label": "Layer 1 · region",
            "elements": [
                {
                    "element_id": "generator_1",
                    "element_label": "Message generator",
                    "element_type": "Generator",
                },
                {
                    "element_id": "cluster_a",
                    "element_label": "Household cluster",
                    "element_type": "Cluster",
                },
                {
                    "element_id": "agent_1",
                    "element_label": "Resident",
                    "element_type": "Agent",
                },
                {
                    "element_id": "agent_2",
                    "element_label": "Prosumer",
                    "element_type": "Agent",
                },
                {
                    "element_id": "agent_3",
                    "element_label": "Guest",
                    "element_type": "Agent",
                },
            ],
            "membership": {"cluster_a": ["agent_3", "agent_1"]},
        },
        {
            "layer_idx": 1,
            "layer_label": "Layer 2",
            "elements": [
                {
                    "element_id": "cluster_b",
                    "element_label": "Empty cluster",
                    "element_type": "Cluster",
                },
                {
                    "element_id": "agent_4",
                    "element_label": "Analyst",
                    "element_type": "Agent",
                },
            ],
            "membership": {"cluster_b": [], "cluster_missing": ["agent_4"]},
        },
    ]


def test_build_hierarchy_groups_source_layers_with_structural_membership() -> None:
    tree = pew.build_hierarchy(_sample_layers())

    assert [layer["layer_label"] for layer in tree] == ["Layer 1 · region", "Layer 2"]

    first = tree[0]
    assert [gen["element_id"] for gen in first["generators"]] == ["generator_1"]
    assert [cluster["element"]["element_id"] for cluster in first["clusters"]] == [
        "cluster_a"
    ]
    # Children keep stable source order regardless of membership ordering.
    assert [
        child["element_id"] for child in first["clusters"][0]["children"]
    ] == ["agent_1", "agent_3"]
    # Cluster children never repeat under single agents.
    assert [single["element_id"] for single in first["singles"]] == ["agent_2"]

    second = tree[1]
    # An empty cluster stays listed with no children; membership for a
    # cluster that is not an editable element is ignored entirely.
    assert second["clusters"][0]["children"] == []
    assert [single["element_id"] for single in second["singles"]] == ["agent_4"]


def test_runtime_draft_clears_only_after_successful_transaction() -> None:
    state: dict = {}
    pew.stage_runtime_input(state, "agent_1", "memory_token_limit", 512)

    def failing_transaction():
        raise RuntimeError("topology transaction failed")

    with pytest.raises(RuntimeError):
        pew.commit_runtime_draft(state, "agent_1", failing_transaction)
    # A failed native transaction retains the staged input.
    assert pew.load_runtime_draft(state, "agent_1")["memory_token_limit"] == 512

    committed: list[str] = []
    value = pew.commit_runtime_draft(
        state,
        "agent_1",
        lambda: committed.append("tx") or "saved-form",
    )
    assert value == "saved-form"
    assert committed == ["tx"]
    assert pew.load_runtime_draft(state, "agent_1") == {}


def test_empty_source_layers_render_as_layer_headings() -> None:
    layers = pew.build_hierarchy(
        [
            {
                "layer_idx": 0,
                "layer_label": "Layer 1",
                "elements": [
                    {
                        "element_id": "agent_1",
                        "element_label": "Resident",
                        "element_type": "Agent",
                    }
                ],
                "membership": {},
            },
            {
                "layer_idx": 1,
                "layer_label": "Layer 2",
                "elements": [],
                "membership": {},
            },
        ]
    )
    assert layers[1]["layer_label"] == "Layer 2"
    rows = list(pew.iter_hierarchy_rows(layers, None))
    empty_layer_rows = [row for row in rows if row.get("layer_label") == "Layer 2"]
    assert len(empty_layer_rows) == 1
    assert empty_layer_rows[0]["has_content"] is False


def test_hierarchy_rows_carry_one_global_selection() -> None:
    rows = list(pew.iter_hierarchy_rows(_sample_tree(), (0, "agent_3")))
    selectable = [row for row in rows if row.get("selectable")]
    selected_rows = [row for row in selectable if row["selected"]]
    assert len(selected_rows) == 1
    assert selected_rows[0]["element_id"] == "agent_3"
    assert selected_rows[0]["layer_idx"] == 0
    labels = [row["label"] for row in rows if row["kind"] == "category"]
    # Categories repeat per layer; layer 2 has no Generators.
    assert labels == [
        "Generators",
        "Agents",
        "Single agents",
        "Agents",
        "Single agents",
    ]
    # Layers and category labels are structural and not selectable.
    assert all(row.get("selectable") is not True for row in rows if row["kind"] == "layer")


def _sample_tree() -> list[dict]:
    return pew.build_hierarchy(_sample_layers())


# ---------------------------------------------------------------------------
# Collapse independence, reveal, and disposable state
# ---------------------------------------------------------------------------


def test_branches_are_initially_closed_and_independent_from_selection() -> None:
    state: dict = {}
    assert pew.load_expanded(state) == set()

    pew.toggle_expanded(state, "layer:0")
    pew.toggle_expanded(state, "cluster:cluster_a")
    assert pew.load_expanded(state) == {"layer:0", "cluster:cluster_a"}

    # Toggling a branch never moves the selection (separate state).
    assert pew.WINDOW_OPEN_KEY not in state
    assert pew.EXPANDED_KEY in state

    pew.toggle_expanded(state, "layer:0")
    assert pew.load_expanded(state) == {"cluster:cluster_a"}


def test_layer_branch_keys_use_layer_ids_or_fall_back_together() -> None:
    from types import SimpleNamespace

    # Unique positive layer ids: one stable key per layer, position-free.
    layers = [SimpleNamespace(layer_id=2), SimpleNamespace(layer_id=7)]
    assert pew.layer_branch_keys(layers) == ["layer-id:2", "layer-id:7"]
    # Any missing or repeated id drops every layer back to positions,
    # so the two key forms never mix and button keys cannot collide.
    assert pew.layer_branch_keys(
        [SimpleNamespace(layer_id=2), SimpleNamespace(layer_id=0)]
    ) == ["layer:0", "layer:1"]
    assert pew.layer_branch_keys(
        [SimpleNamespace(layer_id=3), SimpleNamespace(layer_id=3)]
    ) == ["layer:0", "layer:1"]
    assert pew.layer_branch_keys(
        [SimpleNamespace(layer_id="broken"), SimpleNamespace(layer_id=5)]
    ) == ["layer:0", "layer:1"]


def test_prune_expanded_drops_absent_branches_and_keeps_open_ones() -> None:
    state: dict = {}
    pew.save_expanded(state, {"layer-id:1", "layer-id:9", "cluster:cluster_a"})
    kept = pew.prune_expanded(state, {"layer-id:1", "cluster:cluster_a"})
    assert kept == {"layer-id:1", "cluster:cluster_a"}
    assert pew.load_expanded(state) == kept
    # Pruning with nothing to drop leaves the stored set untouched.
    pew.prune_expanded(state, kept)
    assert pew.load_expanded(state) == kept


def test_runtime_staging_is_disposable_and_never_canonical() -> None:
    state: dict = {}
    canonical = dict(RUNTIME_DEFAULTS)
    snapshot = dict(canonical)

    pew.stage_runtime_input(state, "agent_1", "memory_token_limit", 512)
    values = pew.staged_runtime_values(
        state,
        "agent_1",
        canonical,
        AGENT_RUNTIME_FIELDS,
        RUNTIME_DEFAULTS,
    )
    assert values["memory_token_limit"] == 512
    # Untouched fields still present the saved canonical value.
    assert values["memory_summarize"] is True
    assert canonical == snapshot

    # Unsaved runtime access never becomes the saved gating value.
    pew.stage_runtime_input(state, "agent_1", "self_termination_access", True)
    values = pew.staged_runtime_values(
        state,
        "agent_1",
        canonical,
        AGENT_RUNTIME_FIELDS,
        RUNTIME_DEFAULTS,
    )
    assert values["self_termination_access"] is True
    assert canonical["self_termination_access"] is False

    # Close keeps drafts; only the commit-time clear drops them.
    pew.close_element_window(state)
    assert pew.load_runtime_draft(state, "agent_1")["memory_token_limit"] == 512
    pew.clear_runtime_draft(state, "agent_1")
    values = pew.staged_runtime_values(
        state,
        "agent_1",
        canonical,
        AGENT_RUNTIME_FIELDS,
        RUNTIME_DEFAULTS,
    )
    assert values["memory_token_limit"] == 65000
    assert values["self_termination_access"] is False

    # Generation replacement discards the whole disposable namespace.
    pew.stage_runtime_input(state, "agent_1", "memory_token_limit", 512)
    pew.open_element_window(state)
    pew.toggle_expanded(state, "layer:0")
    pew.discard_element_window_state(state)
    assert pew.load_runtime_draft(state, "agent_1") == {}
    assert pew.window_requested(state) is False
    assert pew.load_expanded(state) == set()


def test_generation_replacement_discards_preview_element_keys() -> None:
    state: dict = {}
    state["active_simulation_project_id"] = "project-a"
    state["active_run_id"] = None
    state["_dashboard_draft_generation"] = ("project-a", None)
    pew.open_element_window(state)
    pew.stage_runtime_input(state, "agent_1", "memory_token_limit", 512)
    state["unrelated_native_state"] = "keep me"

    # A project replacement moves the generation; unrelated native state
    # survives, the disposable Preview namespace does not.
    state["active_simulation_project_id"] = "project-b"
    dashboard_preview.reconcile_draft_generation(state)

    assert pew.window_requested(state) is False
    assert pew.load_runtime_draft(state, "agent_1") == {}
    assert state["unrelated_native_state"] == "keep me"


# ---------------------------------------------------------------------------
# Source-level presentation seams (one editor, hierarchy-only panel)
# ---------------------------------------------------------------------------


def test_preview_panel_is_hierarchy_only_and_original_card_unchanged() -> None:
    hierarchy_source = _source_of("_render_preview_element_hierarchy_card")
    assert "pew.render_hierarchy_panel(" in hierarchy_source
    # The right panel renders hierarchy only: no picker, no inline editor.
    assert "_render_element_settings_element_picker" not in hierarchy_source
    assert "_render_selected_element_setup_fragment" not in hierarchy_source

    setup_source = _source_of("_render_topology_element_setup_card")
    assert "_render_element_settings_element_picker()" in setup_source
    assert "_render_selected_element_setup_fragment(" in setup_source

    source = INTERFACE_PATH.read_text(encoding="utf-8")
    # The Preview shell mounts the hierarchy; Original keeps its card.
    assert "element=_render_preview_element_hierarchy_card" in source
    assert "pew.render_window_host(" in source
    assert "_render_preview_element_window()" in source

    for helper_name in (
        "_render_agent_element_setup_panel",
        "_render_generator_element_setup_panel",
        "_render_cluster_element_setup_panel",
    ):
        helper_source = _source_of(helper_name)
        assert "window_mode: bool = False" in helper_source
        assert "_save_element_settings_transaction" in helper_source
        assert "st.rerun()" in helper_source

    # The window's runtime save is one seam over the same transaction
    # owner; staging and canonical saving stay separate, and the draft
    # clears only through the success-gated commit wrapper.
    runtime_source = _source_of("_save_preview_element_runtime_settings")
    assert "_save_element_settings_transaction" in runtime_source
    assert "pew.commit_runtime_draft" in runtime_source
    # No direct clear in the seam: the only clear point is inside
    # commit_runtime_draft, after the transaction returned.
    assert "clear_runtime_draft" not in runtime_source
    pew_module_source = Path(pew.__file__).read_text(encoding="utf-8")
    commit_source = pew_module_source[
        pew_module_source.index("def commit_runtime_draft"):
    ]
    commit_source = commit_source[:commit_source.index("\ndef ")]
    assert commit_source.index("save()") < commit_source.index("clear_runtime_draft")

    # Agent/Cluster keep one section; Generator combines its whole design.
    for helper_name in (
        "_render_agent_element_setup_panel",
        "_render_cluster_element_setup_panel",
    ):
        helper_source = _source_of(helper_name)
        assert "_element_window_identity_only(" in helper_source
        assert "_element_window_active_design_section(" in helper_source
    generator_source = _source_of("_render_generator_element_setup_panel")
    assert 'active_section="generator_design" if window_mode else None' in generator_source
    for renderer in (
        "render_agent_contract_cards",
        "render_cluster_contract_cards",
        "render_generator_contract_cards",
    ):
        renderer_source = getattr(esc, renderer).__doc__ or ""
        assert renderer_source  # renderers exist and are documented
    card_source = Path(esc.__file__).read_text(encoding="utf-8")
    assert card_source.count("section_only = active_section is not None") == 3

    pew_source = Path(pew.__file__).read_text(encoding="utf-8")
    assert pew_source.count("@st.dialog") == 1
    assert 'width="large"' in pew_source
    assert "dismissible=False" in pew_source


def test_window_close_only_via_explicit_close_and_uses_own_markers() -> None:
    pew_source = Path(pew.__file__).read_text(encoding="utf-8")
    # Escape/backdrop dismissal disabled; the one way out is the button,
    # whose callback reruns only the window host.
    assert re.search(r"st\.button\(\s*[\"']Close[\"'][^)]*on_click=on_close", pew_source)
    # Dedicated Preview markers keep Original dialog styling untouched.
    assert ".preview-element-window" in pew_source
    assert 'class="preview-element-hierarchy-marker"' in pew_source
    # The canvas never opens the window: only the row-select callback
    # requests it.
    canvas_source = _source_of("_render_preview_element_hierarchy_card")
    assert "open_element_window" not in canvas_source
    row_source = _source_of("_on_preview_element_row_select")
    assert "pew.open_element_window" in row_source


# ---------------------------------------------------------------------------
# Mounted Preview behaviour (dialog patched; no provider or dispatch)
# ---------------------------------------------------------------------------


def _preview_app() -> AppTest:
    # FragmentAppTest keeps named fragment registrations across runs, as a
    # real session does; caret clicks rerun the Elements fragment by key.
    app = FragmentAppTest.from_file(str(INTERFACE_PATH), default_timeout=60)
    app.session_state["simulation_dashboard_layout"] = "Preview"
    return app


def _temp_env(temp_dir: str):
    return patch.dict(
        os.environ,
        {
            PROJECT_ROOT_ENV: str(Path(temp_dir) / "projects"),
            "MPLCONFIGDIR": str(Path(temp_dir) / "matplotlib"),
        },
    )


def _hierarchy_row_buttons(app: AppTest):
    return [
        button
        for button in app.button
        if str(button.key or "").startswith("preview_element_select_")
    ]


def test_preview_row_click_syncs_selection_and_opens_window_once() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        with _temp_env(temp_dir):
            with patch.object(pew, "element_window") as window_mock:
                app = _preview_app()
                app.run(timeout=60)
                assert list(app.exception) == []

                _button(app, "Add Layer").click().run(timeout=60)
                _button(app, "Add Agent Node").click().run(timeout=60)
                _button(app, "Add Agent Node").click().run(timeout=60)
                _button(app, "Add Generator Node").click().run(timeout=60)
                assert list(app.exception) == []

                # Adding selects the new element but opens no branch.
                open_layer(app)

                rows = _hierarchy_row_buttons(app)
                assert rows, "hierarchy rows did not mount"
                # The right panel is hierarchy only: the mounted picker and
                # its inline editor are gone in Preview.
                assert "element_settings_element_picker" not in [
                    selectbox.key for selectbox in app.selectbox
                ]

                element_id = str(rows[0].key).removeprefix(
                    "preview_element_select_"
                )
                rows[0].click().run(timeout=60)

                assert list(app.exception) == []
                assert app.session_state[
                    "element_settings_selected_element_id"
                ] == element_id
                assert pew.window_requested(app.session_state) is True
                assert window_mock.call_count == 1

                state = app.session_state["interface_plotly_topology_state"]
                assert state.selected_element_id == element_id
                assert app.session_state["active_layer_idx"] == 0


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def layer_caret(app, layer_idx):
    """Return one layer's open/closed key and its caret button key."""
    branch_key = pew.layer_branch_keys(app.session_state["layer_"])[layer_idx]
    return branch_key, f"preview_element_layer_toggle_{branch_key.partition(':')[2]}"


def open_layer(app, layer_idx: int = 0) -> None:
    """Click one layer's caret so its rows mount (branches start closed)."""

    app.button(key=layer_caret(app, layer_idx)[1]).click().run(timeout=60)
    assert list(app.exception) == []


def test_preview_cluster_rows_nest_children_and_open_shared_settings() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        with _temp_env(temp_dir):
            with patch.object(pew, "element_window") as window_mock:
                app = _preview_app()
                app.run(timeout=60)
                _button(app, "Add Layer").click().run(timeout=60)
                _button(app, "Add Agent Cluster").click().run(timeout=60)
                _button(app, "Add Layer").click().run(timeout=60)
                _button(app, "Add Agent Node").click().run(timeout=60)
                assert list(app.exception) == []

                # Branches start closed: open the cluster's layer so its
                # rows mount before the test looks for them.
                open_layer(app)

                row_keys = [
                    str(row.key) for row in _hierarchy_row_buttons(app)
                ]
                cluster_ids = [
                    key.removeprefix("preview_element_select_")
                    for key in row_keys
                    if key.removeprefix("preview_element_select_").startswith(
                        "cluster"
                    )
                ]
                assert cluster_ids, "cluster row did not mount"
                assert any(
                    button.key
                    and str(button.key).startswith(
                        "preview_element_cluster_toggle_"
                    )
                    for button in app.button
                ), "cluster collapse control did not mount"
                # Clusters start closed: open it so its children mount.
                next(
                    button
                    for button in app.button
                    if str(button.key or "")
                    == "preview_element_cluster_toggle_" + cluster_ids[0]
                ).click().run(timeout=60)
                row_keys = [
                    str(row.key) for row in _hierarchy_row_buttons(app)
                ]
                child_ids = [
                    key.removeprefix("preview_element_select_")
                    for key in row_keys
                    if key.removeprefix("preview_element_select_").startswith(
                        "agent"
                    )
                ]
                # The cluster's children nest beneath it; the standalone
                # agent on the other layer is the only single row.
                assert child_ids, "cluster children did not mount"

                def click_row(element_id: str) -> None:
                    row = next(
                        row
                        for row in _hierarchy_row_buttons(app)
                        if str(row.key).removeprefix("preview_element_select_")
                        == element_id
                    )
                    row.click().run(timeout=60)

                # A child row opens the child agent's own window.
                click_row(child_ids[0])
                assert (
                    app.session_state["element_settings_selected_element_id"]
                    == child_ids[0]
                )
                assert window_mock.call_count >= 1
                child_window_count = window_mock.call_count

                # Collapsing the cluster is independent from selection.
                caret = next(
                    button
                    for button in app.button
                    if str(button.key or "").startswith(
                        "preview_element_cluster_toggle_"
                    )
                )
                caret.click().run(timeout=60)
                assert pew.window_requested(app.session_state) is True
                assert (
                    app.session_state["element_settings_selected_element_id"]
                    == child_ids[0]
                )
                assert (
                    "cluster:" + cluster_ids[0]
                    not in pew.load_expanded(app.session_state)
                )

                # The cluster row itself opens the shared cluster window;
                # AppTest may chain reruns while the flag is set, so only
                # the delta proves the new open.
                click_row(cluster_ids[0])
                assert (
                    app.session_state["element_settings_selected_element_id"]
                    == cluster_ids[0]
                )
                assert window_mock.call_count > child_window_count


def test_canvas_selection_highlights_tree_without_opening_window() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        with _temp_env(temp_dir):
            with patch.object(pew, "element_window") as window_mock:
                app = _preview_app()
                app.run(timeout=60)
                _button(app, "Add Layer").click().run(timeout=60)
                _button(app, "Add Agent Node").click().run(timeout=60)
                _button(app, "Add Agent Node").click().run(timeout=60)
                assert list(app.exception) == []

                state = app.session_state["interface_plotly_topology_state"]
                agent_id = next(
                    node.id
                    for node in pte.get_layer(state, 1).nodes
                    if pte.node_kind(node) == pte.NODE_AGENT
                )
                # Simulate one canvas selection event through the native
                # pending-selection channel.
                app.session_state[
                    "interface_plotly_topology_pending_selected_element"
                ] = agent_id
                app.run(timeout=60)

                assert list(app.exception) == []
                assert (
                    app.session_state["element_settings_selected_element_id"]
                    == agent_id
                )
                assert pew.window_requested(app.session_state) is False
                assert window_mock.call_count == 0


def test_stale_window_target_closes_without_reopening() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        with _temp_env(temp_dir):
            with patch.object(pew, "element_window") as window_mock:
                app = _preview_app()
                app.run(timeout=60)
                _button(app, "Add Layer").click().run(timeout=60)
                _button(app, "Add Agent Node").click().run(timeout=60)
                open_layer(app)
                rows = _hierarchy_row_buttons(app)
                assert rows
                rows[0].click().run(timeout=60)
                assert pew.window_requested(app.session_state) is True
                assert window_mock.call_count == 1

                # An explicit close dismisses the window and does not
                # reopen on the following run.
                pew.close_element_window(app.session_state)
                app.run(timeout=60)
                assert pew.window_requested(app.session_state) is False
                assert window_mock.call_count == 1

                # A stale open intent (deleted element) closes the window:
                # the full-app owner resolves the fresh canonical target
                # before anything renders. Native mirrors may re-pick a
                # still-existing selection afterwards, but the intent is
                # consumed and the window never re-opens.
                plotly_state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                plotly_state.selected_element_id = None
                app.session_state["element_settings_selected_element_id"] = (
                    "deleted_agent"
                )
                pew.open_element_window(app.session_state)
                app.run(timeout=60)
                assert list(app.exception) == []
                assert pew.window_requested(app.session_state) is False
                assert window_mock.call_count == 1


# Regression coverage for actual mounted visibility, rather than collapse state alone.
def _mounted_hierarchy_app() -> AppTest:
    return AppTest.from_string('''
import streamlit as st
from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.test_preview_element_workspace import _sample_layers
layers = _sample_layers() + [{"layer_idx": 2, "layer_label": "Layer 3", "elements": [], "membership": {}}]
if "selection" not in st.session_state:
    st.session_state.selection = (0, "agent_1")
    st.session_state[pew.RUNTIME_DRAFTS_KEY] = {"agent_1": {"memory_token_limit": 43210}}
    st.session_state[pew.EXPANDED_KEY] = {
        "layer:0", "layer:1", "layer:2", "cluster:cluster_a", "cluster:cluster_b",
    }
def select(layer, element):
    st.session_state.selection = (layer, element)
def canvas_select():
    st.session_state.selection = (0, "agent_3")
st.button("New canvas selection", on_click=canvas_select)
pew.render_hierarchy_panel(tree=pew.build_hierarchy(layers), selected=st.session_state.selection,
    session_state=st.session_state, on_select=select)
''').run()


def _mounted_button_keys(app: AppTest) -> set[str]:
    assert not app.exception
    return {str(button.key) for button in app.button}


def test_mounted_collapse_hides_descendants_and_retains_selection_and_draft() -> None:
    app = _mounted_hierarchy_app()
    draft = app.session_state[pew.RUNTIME_DRAFTS_KEY]
    app.button(key="preview_element_cluster_toggle_cluster_a").click().run()
    keys = _mounted_button_keys(app)
    assert "preview_element_select_cluster_a" in keys
    assert "preview_element_select_agent_1" not in keys
    assert "preview_element_select_agent_3" not in keys
    assert "preview_element_select_agent_2" in keys
    assert "preview_element_select_agent_4" in keys
    assert app.session_state.selection == (0, "agent_1")
    app.run()
    assert "preview_element_select_agent_1" not in _mounted_button_keys(app)

    app.button(key="preview_element_layer_toggle_0").click().run()
    keys = _mounted_button_keys(app)
    assert "preview_element_layer_toggle_0" in keys
    assert "preview_element_select_cluster_a" not in keys
    assert "preview_element_cluster_toggle_cluster_a" not in keys
    assert "preview_element_select_generator_1" not in keys
    assert "preview_element_select_agent_2" not in keys
    assert "preview_element_select_agent_4" in keys
    assert "Generators" not in [caption.value for caption in app.caption]
    app.run()
    assert "preview_element_select_cluster_a" not in _mounted_button_keys(app)
    assert app.session_state[pew.RUNTIME_DRAFTS_KEY] == draft
    assert app.session_state.selection == (0, "agent_1")

    # Opening a layer retains its independently collapsed cluster.
    app.button(key="preview_element_layer_toggle_0").click().run()
    assert "preview_element_select_cluster_a" in _mounted_button_keys(app)
    assert "preview_element_select_agent_1" not in _mounted_button_keys(app)
    app.button(key="preview_element_cluster_toggle_cluster_a").click().run()
    assert "preview_element_select_agent_1" in _mounted_button_keys(app)
    app.button(key="preview_element_cluster_toggle_cluster_a").click().run()
    app.button(key="preview_element_layer_toggle_0").click().run()
    # A canvas selection never opens a closed branch: the tree stays
    # closed, the selection still moves and the draft is retained.
    next(button for button in app.button if button.label == "New canvas selection").click().run()
    assert "preview_element_select_agent_1" not in _mounted_button_keys(app)
    assert "preview_element_select_agent_3" not in _mounted_button_keys(app)
    assert app.session_state.selection == (0, "agent_3")
    assert app.session_state[pew.RUNTIME_DRAFTS_KEY] == draft


def test_mounted_empty_notes_collapse_and_ids_are_hover_help_only() -> None:
    app = _mounted_hierarchy_app()
    notes = lambda: [caption.value for caption in app.caption]
    assert "No editable elements on this layer yet." in notes()
    assert "No child agents in this cluster yet." in notes()
    assert "agent_1" not in notes()
    assert app.button(key="preview_element_select_agent_1").proto.help == "ID: agent_1"
    app.button(key="preview_element_layer_toggle_2").click().run()
    assert "No editable elements on this layer yet." not in notes()
    app.button(key="preview_element_cluster_toggle_cluster_b").click().run()
    assert "No child agents in this cluster yet." not in notes()
    assert "preview_element_select_cluster_b" in _mounted_button_keys(app)
    app.button(key="preview_element_layer_toggle_2").click().run()
    assert "No editable elements on this layer yet." in notes()


@pytest.mark.parametrize("label,key,synthetic,expected", [
    ("Layer 1", "", False, "Layer 1"),
    ("  layer 1  ", "", False, "Layer 1"),
    ("District North", "", False, "Layer 1 · District North"),
    ("", "custom-key", False, "Layer 1 · custom-key"),
    ("", "", False, "Layer 1"),
    ("Layer 1", "", True, "Cross · low -> high"),
])
def test_preview_layer_label_deduplicates_only_default_name(label, key, synthetic, expected) -> None:
    from types import SimpleNamespace
    namespace = {"Any": object, "_is_cross_layer_synthetic": lambda obj: synthetic}
    exec(_source_of("_layer_option_label"), namespace)
    layer = SimpleNamespace(layer_label=label, layer_key=key,
                            layer_meta={"bottom_layer_key": "low", "top_layer_key": "high"})
    assert namespace["_layer_option_label"](layer, 0) == expected


@pytest.mark.parametrize("kind", ["Agent", "Generator", "Cluster"])
def test_mounted_window_navigation_runtime_first_preserves_keys_and_memory(kind: str) -> None:
    # Mount the production navigation with isolated editor/state dependencies.
    # Conditional sections and callback arguments are supplied as native owners do.
    source = '''
import streamlit as st
from typing import Any
ELEMENT_SETTINGS_VIEW_CONTRACT = "design"
ELEMENT_SETTINGS_VIEW_SETTINGS = "runtime"
kind = KIND
sections = [("identity", "Identity"), ("profile", "Profile variables")]
if kind == "Generator":
    sections = [("generator_design", "Generator design")]
else:
    sections += [("self_termination", "Self termination"), ("temporary_exit", "Temporary exit")]
st.session_state.setdefault("view", "design")
st.session_state.setdefault("section", "profile")
st.session_state.setdefault("draft", {"budget": 123})
def _is_generator_identifier(element): return kind == "Generator"
def _element_settings_view_labels(element): return "Design", kind + " runtime"
def _preview_element_settings_view(element): return st.session_state.view
def _element_window_active_section(target): return st.session_state.section
def _element_window_identity_only(target): return st.session_state.section == "identity"
def _element_window_design_sections(target): return sections
def _set_element_settings_view(element, view):
    st.session_state.view = view
    st.session_state.last_target = element
def _expand_element_window_design_section(element, section):
    _set_element_settings_view(element, "design")
    st.session_state.section = section
''' .replace("KIND", repr(kind))
    source += "\n" + _source_of("_render_element_window_navigation")
    source += '\n_render_element_window_navigation({"element_id": "element-1"})\n'
    app = AppTest.from_string(source).run()
    assert not app.exception
    assert app.button[0].label == kind + " runtime"
    assert app.button[0].key == f"preview_element_nav_button_{2 if kind == 'Generator' else 5}"
    assert app.button[1].key == "preview_element_nav_button_1"
    assert app.session_state.view == "design"
    assert app.session_state.section == "profile"
    assert len(app.get("divider")) == 1
    app.button[0].click().run()
    assert app.session_state.view == "runtime"
    assert app.session_state.last_target == "element-1"
    app.run()
    assert app.session_state.view == "runtime"
    label = "Generator design" if kind == "Generator" else "Profile variables"
    next(button for button in app.button if button.label == label).click().run()
    assert app.session_state.view == "design"
    assert app.session_state.section == ("generator_design" if kind == "Generator" else "profile")
    if kind == "Generator":
        assert [b.label for b in app.button] == ["Generator runtime", "Generator design"]
        assert not app.caption
    assert app.session_state.draft == {"budget": 123}
    assert not app.exception


# ---------------------------------------------------------------------------
# Collapse-aware traversal and caret routing
# ---------------------------------------------------------------------------


def _overlapping_tree() -> list[dict]:
    """Sample tree plus an overlapping cluster and an empty layer."""

    layers = _sample_layers()
    layers[0]["elements"].append(
        {"element_id": "cluster_c", "element_label": "Overlap", "element_type": "Cluster"}
    )
    layers[0]["membership"]["cluster_c"] = ["agent_1"]
    layers.append({"layer_idx": 2, "layer_label": "Layer 3", "elements": [], "membership": {}})
    return pew.build_hierarchy(layers)


_BRANCH_KEYS = (
    "layer:0", "layer:1", "layer:2",
    "cluster:cluster_a", "cluster:cluster_b", "cluster:cluster_c",
)


def _previously_visible(rows: list[dict], collapsed: set[str]) -> list[dict]:
    """What the unpruned renderer actually showed for ``collapsed``.

    Mirrors its skip rules: rows under a closed layer were dropped, and a
    nested child rendered only while the last cluster row was open.
    """

    visible, layer_open, cluster_open = [], False, False
    for row in rows:
        if row["kind"] == "layer":
            layer_open, cluster_open = row["key"] not in collapsed, False
        elif not layer_open:
            continue
        elif row["kind"] == "category":
            cluster_open = False
        elif row.get("nested"):
            if not cluster_open:
                continue
        else:
            cluster_open = bool(row.get("collapsible")) and (
                f"cluster:{row['element_id']}" not in collapsed
            )
        visible.append(row)
    return visible


def test_none_expanded_keeps_the_unfiltered_traversal() -> None:
    tree = _overlapping_tree()
    full = list(pew.iter_hierarchy_rows(tree, (0, "agent_1")))
    assert list(pew.iter_hierarchy_rows(tree, (0, "agent_1"), expanded=None)) == full
    assert list(pew.iter_hierarchy_rows(tree, (0, "agent_1"), expanded=set(_BRANCH_KEYS))) == full
    # An empty expanded set is the closed default: layer headings only.
    closed = list(pew.iter_hierarchy_rows(tree, (0, "agent_1"), expanded=set()))
    assert [row["kind"] for row in closed] == ["layer", "layer", "layer"]
    # Overlapping membership: agent_1 nests under both clusters.
    nested = [row["element_id"] for row in full if row.get("nested")]
    assert nested.count("agent_1") == 2


def test_pruned_rows_match_previous_visible_output_for_every_branch_state() -> None:
    import itertools

    tree = _overlapping_tree()
    for selected in (None, (0, "agent_1"), (1, "agent_4")):
        full = list(pew.iter_hierarchy_rows(tree, selected))
        for size in range(len(_BRANCH_KEYS) + 1):
            for closed in itertools.combinations(_BRANCH_KEYS, size):
                collapsed = set(closed)
                pruned = list(pew.iter_hierarchy_rows(
                    tree, selected, expanded=set(_BRANCH_KEYS) - collapsed,
                ))
                assert pruned == _previously_visible(full, collapsed), (selected, collapsed)


def test_closed_branches_are_never_visited(monkeypatch) -> None:
    visited: list[str] = []
    original = pew._selectable_row

    def counted(layer, element, selected):
        visited.append(element["element_id"])
        return original(layer, element, selected)

    monkeypatch.setattr(pew, "_selectable_row", counted)
    tree = _overlapping_tree()

    def visits(collapsed):
        visited.clear()
        list(pew.iter_hierarchy_rows(
            tree, None, expanded=set(_BRANCH_KEYS) - set(collapsed),
        ))
        return list(visited)

    everything = visits(set())
    assert everything == [
        "generator_1", "cluster_a", "agent_1", "agent_3", "cluster_c",
        "agent_1", "agent_2", "cluster_b", "agent_4",
    ]
    # A closed layer visits none of its descendants.
    assert visits({"layer:0"}) == ["cluster_b", "agent_4"]
    # A closed cluster visits its own row only; the overlapping cluster
    # still yields the shared child.
    assert visits({"cluster:cluster_a"}) == [
        "generator_1", "cluster_a", "cluster_c", "agent_1", "agent_2",
        "cluster_b", "agent_4",
    ]
    # Empty branches: closing the empty cluster/layer changes nothing visited.
    assert visits({"cluster:cluster_b", "layer:2"}) == everything
    assert visits(set(_BRANCH_KEYS)) == []


def test_render_hierarchy_panel_routes_carets_through_on_toggle() -> None:
    app = AppTest.from_string('''
import streamlit as st
from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.test_preview_element_workspace import _sample_layers
st.session_state.setdefault("toggled", [])
if pew.EXPANDED_KEY not in st.session_state:
    st.session_state[pew.EXPANDED_KEY] = {
        "layer:0", "layer:1", "cluster:cluster_a", "cluster:cluster_b",
    }
def on_toggle(node_key):
    st.session_state.toggled.append(node_key)
    pew.toggle_expanded(st.session_state, node_key)
pew.render_hierarchy_panel(tree=pew.build_hierarchy(_sample_layers()), selected=None,
    session_state=st.session_state, on_select=lambda *_: None, on_toggle=on_toggle)
''').run()
    assert not app.exception
    app.button(key="preview_element_cluster_toggle_cluster_a").click().run()
    app.button(key="preview_element_layer_toggle_1").click().run()
    assert app.session_state.toggled == ["cluster:cluster_a", "layer:1"]
    assert pew.load_expanded(app.session_state) == {"layer:0", "cluster:cluster_b"}
    keys = {str(button.key) for button in app.button}
    assert "preview_element_select_agent_1" not in keys
    assert "preview_element_select_cluster_b" not in keys
    assert "preview_element_select_agent_2" in keys


# ---------------------------------------------------------------------------
# Closed-by-default hierarchy and lazily loaded layers
# ---------------------------------------------------------------------------


def test_mounted_hierarchy_starts_closed_with_layer_headings_only() -> None:
    app = AppTest.from_string('''
import streamlit as st
from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.test_preview_element_workspace import _sample_layers
pew.render_hierarchy_panel(tree=pew.build_hierarchy(_sample_layers()), selected=None,
    session_state=st.session_state, on_select=lambda *_: None)
''').run()
    assert _mounted_button_keys(app) == {
        "preview_element_layer_toggle_0",
        "preview_element_layer_toggle_1",
    }
    assert all(str(button.label).startswith("▸") for button in app.button)

    app.button(key="preview_element_layer_toggle_0").click().run()
    keys = _mounted_button_keys(app)
    assert {
        "preview_element_select_generator_1",
        "preview_element_select_cluster_a",
        "preview_element_cluster_toggle_cluster_a",
        "preview_element_select_agent_2",
    } <= keys
    # Clusters start closed as well, and other layers stay closed.
    assert "preview_element_select_agent_1" not in keys
    assert "preview_element_select_agent_4" not in keys


def test_unloaded_closed_layer_keeps_its_content_flag() -> None:
    tree = pew.build_hierarchy(
        [
            {"layer_idx": 0, "layer_label": "Layer 1", "elements": [],
             "membership": {}, "has_content": True},
            {"layer_idx": 1, "layer_label": "Layer 2", "elements": [],
             "membership": {}, "has_content": False},
        ]
    )
    rows = list(pew.iter_hierarchy_rows(tree, None, expanded=set()))
    assert [(row["layer_idx"], row["has_content"]) for row in rows] == [
        (0, True),
        (1, False),
    ]


def _payload_namespace(layers, calls: list[str]) -> dict:
    from types import SimpleNamespace

    def label(node_object, element_id):
        calls.append(element_id)
        return element_id.upper()

    def membership(layer):
        calls.append("membership")
        return {"cluster_1": {"agent_1"}} if layer is layers[0] else {}

    namespace = {
        "Any": object,
        "st": SimpleNamespace(session_state={"layer_": layers}),
        "pew": pew,
        "_is_cross_layer_synthetic": lambda layer: False,
        "_layer_option_label": lambda layer, idx: f"Layer {idx + 1}",
        "_is_element_settings_candidate": (
            lambda element_id, node_data: not element_id.startswith("note")
        ),
        "_element_settings_node_label": label,
        "_element_settings_node_type": (
            lambda element_id, node_data: "Cluster"
            if element_id.startswith("cluster")
            else "Agent"
        ),
        "resolve_cluster_membership": membership,
    }
    exec(_source_of("_preview_hierarchy_layer_payloads"), namespace)
    return namespace


def test_preview_payloads_load_only_open_layers() -> None:
    from types import SimpleNamespace

    node = lambda node_id: SimpleNamespace(id=node_id, data={})
    layers = [
        SimpleNamespace(nodes=[node("agent_1"), node("note_0"), node("cluster_1")]),
        SimpleNamespace(nodes=[node("agent_2")]),
        SimpleNamespace(nodes=[node("note_1")]),
    ]
    calls: list[str] = []
    build = _payload_namespace(layers, calls)["_preview_hierarchy_layer_payloads"]

    payloads = build({0})
    assert [payload["layer_idx"] for payload in payloads] == [0, 1, 2]
    assert [element["element_id"] for element in payloads[0]["elements"]] == [
        "agent_1",
        "cluster_1",
    ]
    assert payloads[0]["membership"] == {"cluster_1": ["agent_1"]}
    assert "has_content" not in payloads[0]
    # Closed layers are headings only: no labels, types or membership.
    assert payloads[1] == {
        "layer_idx": 1, "branch_key": "layer:1", "layer_label": "Layer 2",
        "elements": [], "membership": {}, "has_content": True,
    }
    assert payloads[2]["has_content"] is False
    assert calls == ["agent_1", "cluster_1", "membership"]

    # Everything closed still reports which layers have content.
    calls.clear()
    closed = build(set())
    assert [payload.get("has_content") for payload in closed] == [True, True, False]
    assert calls == []

    # None loads every layer, as before.
    calls.clear()
    full = build(None)
    assert [len(payload["elements"]) for payload in full] == [2, 1, 0]
    assert calls.count("membership") == 3


def test_preview_payloads_are_empty_without_any_editable_element() -> None:
    from types import SimpleNamespace

    layers = [SimpleNamespace(nodes=[SimpleNamespace(id="note_1", data={})])]
    build = _payload_namespace(layers, [])["_preview_hierarchy_layer_payloads"]
    assert build(set()) == []
    assert build({0}) == []
