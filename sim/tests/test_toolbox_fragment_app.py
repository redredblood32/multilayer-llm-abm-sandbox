from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from streamlit.components.v2.component_manager import BidiComponentManager
from streamlit.runtime import Runtime
from streamlit.runtime.caching.storage.dummy_cache_storage import (
    MemoryCacheStorageManager,
)
try:
    from streamlit.runtime.dataframe_source_manager import DataframeSourceManager
except ModuleNotFoundError:  # Streamlit >= 1.53 removed this runtime service.
    class DataframeSourceManager:
        pass
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.runtime.pages_manager import PagesManager
from streamlit.runtime.scriptrunner import RerunData
from streamlit.runtime.scriptrunner.script_cache import ScriptCache
from streamlit.runtime.scriptrunner_utils.script_requests import ScriptRequests
from streamlit.runtime.state.common import TESTING_KEY
from streamlit.runtime.state.safe_session_state import SafeSessionState
from streamlit.runtime.state.session_state import SessionState
from streamlit.testing.v1.local_script_runner import (
    LocalScriptRunner,
    require_widgets_deltas,
)
from streamlit.testing.v1.util import patch_config_options
from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs.isolated_layer_layout_helpers import (
    build_isolated_import_layout,
)
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot


def _session_value(session_state: Any, key: str, default: Any) -> Any:
    try:
        return session_state[key]
    except KeyError:
        return default


def _legacy_session_snapshot(session_state: Any) -> dict[str, Any]:
    def value(key: str, default: Any) -> Any:
        return _session_value(session_state, key, default)

    layers: list[dict[str, Any]] = []
    for layer in list(session_state["layer_"] or []):
        layers.append(
            {
                "layer_id": int(layer.layer_id),
                "kind": str(getattr(layer, "layer_kind", "") or ""),
                "key": str(getattr(layer, "layer_key", "") or ""),
                "nodes": [
                    {
                        "id": str(node.id),
                        "xy": list(pte.node_xy(node)),
                        "data": deepcopy(node.data),
                    }
                    for node in layer.nodes
                ],
                "edges": [
                    {
                        "source": str(edge.source),
                        "target": str(edge.target),
                        "kind": (
                            pte.edge_kind(edge)
                            if hasattr(edge, "data")
                            else str(getattr(edge, "edge_type", "") or "")
                        ),
                    }
                    for edge in layer.edges
                ],
                "node_form": deepcopy(layer.node_form),
                "cluster_membership": {
                    cluster_id: sorted(child_ids)
                    for cluster_id, child_ids in layer.cluster_membership.items()
                },
                "cluster_form": deepcopy(layer.cluster_form),
                "edge_metadata": deepcopy(layer.edge_metadata),
            }
        )
    flow_state = value("flow_state", None)
    return {
        "layers": layers,
        "active_layer_idx": value("active_layer_idx", None),
        "collapsed_by_layer": {
            str(layer_idx): sorted(cluster_ids)
            for layer_idx, cluster_ids in dict(
                value("collapsed_by_layer", {}) or {}
            ).items()
        },
        "flow_selected": str(
            getattr(flow_state, "selected_id", "") or ""
        ),
        "agents": deepcopy(value("agent_descriptors", {})),
        "generators": deepcopy(
            value("generator_descriptors", {})
        ),
        "imports": deepcopy(
            value("element_import_context", {})
        ),
    }


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _fragment_id_for_multiselect(
    runner: LocalScriptRunner,
    label: str,
) -> str:
    for message in runner.forward_msgs():
        if not message.HasField("delta"):
            continue
        element = message.delta.new_element
        if not element.HasField("multiselect"):
            continue
        if element.multiselect.label == label:
            fragment_id = str(message.delta.fragment_id or "")
            assert fragment_id
            return fragment_id
    raise AssertionError(f"No fragment-owned multiselect found for {label!r}")


def _runtime_with_fragment_support() -> Any:
    mock_runtime = MagicMock(spec=Runtime)
    mock_runtime.media_file_mgr = MediaFileManager(
        MemoryMediaFileStorage("/mock/media")
    )
    mock_runtime.dataframe_source_mgr = DataframeSourceManager()
    mock_runtime.cache_storage_manager = MemoryCacheStorageManager()
    bidi_component_manager = BidiComponentManager()
    bidi_component_manager.discover_and_register_components(
        start_file_watching=False
    )
    mock_runtime.bidi_component_registry = bidi_component_manager
    return mock_runtime


@pytest.mark.parametrize(
    ("label", "owning_counter", "selected_value"),
    [
        ("Visible layers", "fragment_scope_visibility_runs", 1),
        ("Source(s)", "fragment_scope_edge_runs", "agent-001"),
        ("Target(s)", "fragment_scope_edge_runs", "agent-002"),
        (
            "Element(s) to remove",
            "fragment_scope_removal_runs",
            "agent-001",
        ),
        (
            "Directed edges to remove",
            "fragment_scope_removal_runs",
            "agent-001->agent-002",
        ),
    ],
)
def test_multiselect_rerun_executes_only_its_owning_microfragment(
    label: str,
    owning_counter: str,
    selected_value: Any,
) -> None:
    script_path = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "toolbox_microfragment_scope_app.py"
    )
    raw_session_state = SessionState()
    raw_session_state[TESTING_KEY] = {}
    session_state = SafeSessionState(raw_session_state, lambda: None)
    script_cache = ScriptCache()
    PagesManager.uses_pages_directory = None
    pages_manager = PagesManager(
        str(script_path),
        script_cache,
        setup_watcher=False,
    )
    Runtime._instance = _runtime_with_fragment_support()
    try:
        initial_runner = LocalScriptRunner(
            str(script_path),
            session_state,
            pages_manager,
        )
        with patch_config_options({"global.appTest": True}):
            tree = initial_runner.run(timeout=10)

        fragment_id = _fragment_id_for_multiselect(initial_runner, label)
        selector = next(
            widget for widget in tree.multiselect if widget.label == label
        )
        assert selector.options
        tree._runner = SimpleNamespace(session_state=session_state)
        selector.set_value([selected_value])
        widget_states = tree.get_widget_states()
        topology_before = canonical_toolbox_snapshot(
            deepcopy(session_state["fragment_scope_topology_state"])
        )
        counters_before = {
            key: int(_session_value(session_state, key, 0))
            for key in (
                "fragment_scope_full_runs",
                "fragment_scope_visibility_runs",
                "fragment_scope_edge_runs",
                "fragment_scope_removal_runs",
                "fragment_scope_commits",
            )
        }

        fragment_runner = LocalScriptRunner(
            str(script_path),
            session_state,
            pages_manager,
        )
        fragment_runner._fragment_storage = initial_runner._fragment_storage
        fragment_runner._requests = ScriptRequests()
        fragment_runner._requests.request_rerun(
            RerunData(
                widget_states=widget_states,
                fragment_id_queue=[fragment_id],
                is_fragment_scoped_rerun=True,
            )
        )
        with patch_config_options({"global.appTest": True}):
            fragment_runner.start()
            require_widgets_deltas(fragment_runner, timeout=10)

        for counter in (
            "fragment_scope_visibility_runs",
            "fragment_scope_edge_runs",
            "fragment_scope_removal_runs",
        ):
            expected = counters_before[counter] + int(counter == owning_counter)
            assert int(session_state[counter]) == expected
        assert int(session_state["fragment_scope_full_runs"]) == (
            counters_before["fragment_scope_full_runs"]
        )
        assert int(_session_value(session_state, "fragment_scope_commits", 0)) == (
            counters_before["fragment_scope_commits"]
        )
        assert canonical_toolbox_snapshot(
            deepcopy(session_state["fragment_scope_topology_state"])
        ) == topology_before
        assert fragment_runner.events[-1].name == "SHUTDOWN"
    finally:
        Runtime._instance = None


def test_add_form_stages_without_mutation_then_commits_to_selected_layer() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            assert list(app.exception) == []

            before_state = canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            )
            before_legacy = _legacy_session_snapshot(app.session_state)
            assert before_state["active"] == 2

            app.selectbox(
                key="interface_plotly_topology_add_layer_target"
            ).set_value(1).run(timeout=30)

            staged_state = canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            )
            assert staged_state == before_state
            assert _legacy_session_snapshot(app.session_state) == before_legacy

            _button(app, "Add Agent Node").click().run(timeout=30)
            assert list(app.exception) == []

            state = app.session_state["interface_plotly_topology_state"]
            added_agent = next(iter(state.agent_descriptors))
            assert pte.node_layer_id(pte.get_node(state, added_agent)) == 1
            assert state.active_layer_id == 1
            assert app.session_state["active_layer_idx"] == 0
            assert added_agent in app.session_state["agent_descriptors"]
            assert added_agent in app.session_state["layer_"][0].node_form


def test_hide_clusters_stages_until_apply_and_never_uses_stale_state() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Cluster").click().run(timeout=30)
            assert list(app.exception) == []

            state = app.session_state["interface_plotly_topology_state"]
            cluster_id = next(
                node.id
                for node in pte.all_nodes(state)
                if pte.node_kind(node) == pte.NODE_CLUSTER
            )
            child_ids = set(
                pte.get_layer(state, 1).cluster_membership[cluster_id]
            )
            selection_key = "interface_plotly_topology_hide_clusters"
            apply_key = "interface_plotly_topology_hide_clusters_apply"
            cards_before = deepcopy(
                _session_value(
                    app.session_state,
                    "element_settings_card_state_registry",
                    {},
                )
            )
            canonical_before = canonical_toolbox_snapshot(deepcopy(state))
            legacy_before = _legacy_session_snapshot(app.session_state)

            app.multiselect(key=selection_key).set_value(
                [cluster_id]
            ).run(timeout=30)
            app.run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == canonical_before
            assert _legacy_session_snapshot(app.session_state) == legacy_before
            assert _session_value(
                app.session_state,
                "element_settings_card_state_registry",
                {},
            ) == cards_before

            app.button(key=apply_key).click().run(timeout=30)

            assert list(app.exception) == []
            collapsed_state = app.session_state[
                "interface_plotly_topology_state"
            ]
            assert collapsed_state.collapsed_by_layer[1] == {cluster_id}
            assert collapsed_state.render_revision == (
                canonical_before["revision"] + 1
            )
            assert app.session_state["collapsed_by_layer"] == {
                0: {cluster_id}
            }
            rendered_ids = {
                node.id for node in pte.visible_nodes(collapsed_state)
            }
            assert cluster_id in rendered_ids
            assert child_ids.isdisjoint(rendered_ids)
            assert any(
                "Cluster visibility updated" in toast.value
                for toast in app.toast
            )

            collapsed_snapshot = canonical_toolbox_snapshot(
                deepcopy(collapsed_state)
            )
            app.button(key=apply_key).click().run(timeout=30)
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == collapsed_snapshot

            app.multiselect(key=selection_key).set_value([]).run(timeout=30)
            assert app.session_state[
                "interface_plotly_topology_state"
            ].collapsed_by_layer[1] == {cluster_id}
            app.button(key=apply_key).click().run(timeout=30)

            expanded_state = app.session_state[
                "interface_plotly_topology_state"
            ]
            assert expanded_state.collapsed_by_layer[1] == set()
            assert app.session_state["collapsed_by_layer"] == {0: set()}
            assert child_ids.issubset(
                {node.id for node in pte.visible_nodes(expanded_state)}
            )


def test_visible_layers_stage_until_apply_and_remain_available_when_locked() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            assert list(app.exception) == []

            selection_key = (
                "interface_plotly_topology_visible_layers_widget"
            )
            before = canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            )
            app.multiselect(key=selection_key).set_value([1]).run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before
            assert _button(app, "Apply Visible Layers").disabled is False

            app.session_state["is_network_locked"] = True
            app.run(timeout=30)
            assert _button(app, "Apply Visible Layers").disabled is False

            _button(app, "Apply Visible Layers").click().run(timeout=30)
            assert list(app.exception) == []
            applied = app.session_state["interface_plotly_topology_state"]
            assert applied.visible_layer_ids == {1}
            assert app.session_state[selection_key] == [1]
            assert _button(app, "Apply Visible Layers").disabled is True


def test_edge_and_removal_selections_stage_until_their_actions() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            assert list(app.exception) == []

            state = app.session_state["interface_plotly_topology_state"]
            agent_ids = sorted(pte.visible_node_ids(state))
            source_id, target_id = agent_ids
            before = canonical_toolbox_snapshot(deepcopy(state))
            cards_before = deepcopy(
                _session_value(
                    app.session_state,
                    "element_settings_card_state_registry",
                    {},
                )
            )

            app.multiselect(
                key="interface_plotly_topology_edge_sources"
            ).set_value([source_id]).run(timeout=30)
            app.multiselect(
                key="interface_plotly_topology_edge_targets"
            ).set_value([target_id]).run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before
            assert _session_value(
                app.session_state,
                "element_settings_card_state_registry",
                {},
            ) == cards_before
            assert _button(app, "Add Directed Edges").disabled is False

            _button(app, "Add Directed Edges").click().run(timeout=30)
            added = app.session_state["interface_plotly_topology_state"]
            assert pte.edge_exists(added, source_id, target_id)
            edge_count = len(pte.all_edges(added))

            edge_key = f"{source_id}->{target_id}"
            before_edge_removal = canonical_toolbox_snapshot(
                deepcopy(added)
            )
            app.multiselect(
                key="interface_plotly_topology_remove_edges"
            ).set_value([edge_key]).run(timeout=30)
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before_edge_removal
            assert _button(app, "Remove Selected Edges").disabled is False

            _button(app, "Remove Selected Edges").click().run(timeout=30)
            removed_edge_state = app.session_state[
                "interface_plotly_topology_state"
            ]
            assert len(pte.all_edges(removed_edge_state)) == edge_count - 1
            assert not pte.edge_exists(
                removed_edge_state,
                source_id,
                target_id,
            )

            before_element_removal = canonical_toolbox_snapshot(
                deepcopy(removed_edge_state)
            )
            app.multiselect(
                key="interface_plotly_topology_remove_elements"
            ).set_value([target_id]).run(timeout=30)
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before_element_removal
            assert _button(app, "Remove Selected Elements").disabled is False

            _button(app, "Remove Selected Elements").click().run(timeout=30)
            removed_element_state = app.session_state[
                "interface_plotly_topology_state"
            ]
            assert target_id not in pte.node_by_id(removed_element_state)
            pte.validate_topology_identity_integrity(removed_element_state)


def test_duplicate_layers_uses_shared_selector_and_focuses_detached_copy() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                "SIMULATION_ARTIFACT_RUNTIME_ROOT": str(temp_root / "artifacts"),
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30)
            # This scenario exercises the Original layout's element picker.
            app.session_state["_simulation_dashboard_layout_override"] = "Original"
            app.run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Generator Node").click().run(timeout=30)
            assert list(app.exception) == []

            layer_selectors = [
                widget
                for widget in app.multiselect
                if widget.label == "Layer(s)"
            ]
            duplicate_buttons = [
                button
                for button in app.button
                if button.label == "Duplicate Layers"
            ]
            assert len(layer_selectors) == 1
            assert len(duplicate_buttons) == 1
            assert duplicate_buttons[0].disabled is True

            state = app.session_state["interface_plotly_topology_state"]
            source_generator = next(
                node
                for node in pte.all_nodes(state)
                if pte.node_kind(node) == pte.NODE_GENERATOR
            )
            source_layer = pte.get_layer(
                state,
                pte.node_layer_id(source_generator),
            )
            authored = {
                **state.generator_descriptors[source_generator.id],
                "id": source_generator.id,
                "narrative": f"Submitted design for {source_generator.id}",
                "generator_contract": {
                    "owner": source_generator.id,
                    "lookalike": f"{source_generator.id}0",
                },
            }
            state.generator_descriptors[source_generator.id] = deepcopy(
                authored
            )
            source_layer.node_form[source_generator.id] = deepcopy(authored)
            app.session_state["generator_descriptors"][
                source_generator.id
            ] = deepcopy(authored)
            source_legacy_layer = next(
                layer
                for layer in app.session_state["layer_"]
                if int(layer.layer_id) == source_layer.layer_id
            )
            source_legacy_layer.node_form[source_generator.id] = deepcopy(
                authored
            )
            app.session_state[
                f"contract_editor_buffer_{source_generator.id}"
            ] = {"unsaved": True}

            before = canonical_toolbox_snapshot(deepcopy(state))
            layer_selectors[0].set_value([1]).run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before
            assert _button(app, "Duplicate Layers").disabled is False
            assert _button(app, "Swap Contents").disabled is True
            assert _button(app, "Remove Layers").disabled is False

            app.multiselect(
                key="interface_plotly_topology_layer_action_layers"
            ).set_value([1, 2]).run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before
            assert _button(app, "Duplicate Layers").disabled is False
            assert _button(app, "Swap Contents").disabled is False
            assert _button(app, "Remove Layers").disabled is True
            source_buffer_before = deepcopy(
                app.session_state[
                    f"contract_editor_buffer_{source_generator.id}"
                ]
            )
            stale_id = "generator-999"
            app.session_state["contract_editor_active_element_id"] = stale_id
            app.session_state["contract_editor_buffer_generator-999"] = {
                "orphan": True
            }
            app.session_state["element_settings_save_receipts"] = {
                source_generator.id: {"valid": True},
                stale_id: {"stale": True},
            }
            app.session_state[
                "element_settings_card_state_registry"
            ] = {
                source_generator.id: {"valid": True},
                stale_id: {"stale": True},
            }
            app.session_state["flow_state"].selected_id = stale_id

            _button(app, "Duplicate Layers").click().run(timeout=30)

            assert list(app.exception) == []
            duplicated = app.session_state[
                "interface_plotly_topology_state"
            ]
            assert sorted(layer.layer_id for layer in duplicated.layer_) == [
                1,
                2,
                3,
                4,
            ]
            assert duplicated.visible_layer_ids == {1, 2, 3, 4}
            copied_generator = next(
                node
                for node in pte.get_layer(duplicated, 4).nodes
                if pte.node_kind(node) == pte.NODE_GENERATOR
            )
            assert duplicated.selected_element_id == copied_generator.id
            assert app.session_state[
                "element_settings_selected_element_id"
            ] == copied_generator.id
            assert app.session_state[
                "element_settings_selected_layer_idx"
            ] == 3
            assert app.session_state[
                "element_settings_element_picker"
            ] == (3, copied_generator.id)
            assert app.session_state["flow_state"].selected_id == (
                copied_generator.id
            )

            copied_settings = duplicated.generator_descriptors[
                copied_generator.id
            ]
            assert copied_settings["narrative"] == (
                f"Submitted design for {copied_generator.id}"
            )
            assert copied_settings["generator_contract"] == {
                "owner": copied_generator.id,
                "lookalike": f"{source_generator.id}0",
            }
            assert (
                duplicated.generator_descriptors[source_generator.id]
                == authored
            )
            copied_buffer = _session_value(
                app.session_state,
                f"contract_editor_buffer_{copied_generator.id}",
                None,
            )
            assert copied_buffer != {"unsaved": True}
            assert (
                f"contract_editor_status_{copied_generator.id}"
                not in app.session_state
            )
            assert app.session_state[
                f"contract_editor_buffer_{source_generator.id}"
            ] == source_buffer_before
            assert app.session_state["contract_editor_active_element_id"] is None
            assert "contract_editor_buffer_generator-999" not in app.session_state
            assert app.session_state["element_settings_save_receipts"] == {
                source_generator.id: {"valid": True}
            }
            reconciled_cards = app.session_state[
                "element_settings_card_state_registry"
            ]
            assert stale_id not in reconciled_cards
            assert reconciled_cards[source_generator.id] == {"valid": True}
            # Runtime settings mount for the selected copy. The source card holds
            # a UI draft and must not be cloned into the new generator.
            assert reconciled_cards.get(copied_generator.id) != {"valid": True}
            assert app.selectbox(key=f"generator_abm_snapshot_access_{copied_generator.id}")
            assert any(
                "Duplicated 2 layers, 2 elements, and 0 relationships."
                in toast.value
                for toast in app.toast
            )

            stable_snapshot = canonical_toolbox_snapshot(
                deepcopy(duplicated)
            )
            app.run(timeout=30)
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == stable_snapshot

            _button(app, "Duplicate Layers").click().run(timeout=30)
            repeated = app.session_state[
                "interface_plotly_topology_state"
            ]
            layer_ids = [layer.layer_id for layer in repeated.layer_]
            element_ids = [node.id for node in pte.all_nodes(repeated)]
            assert len(layer_ids) == len(set(layer_ids)) == 6
            assert len(element_ids) == len(set(element_ids)) == 6
            pte.validate_topology_identity_integrity(repeated)

            app.session_state["is_network_locked"] = True
            app.run(timeout=30)
            assert list(app.exception) == []
            assert _button(app, "Duplicate Layers").disabled is True
            assert _button(app, "Swap Contents").disabled is True
            assert _button(app, "Remove Layers").disabled is True


def test_duplicate_layers_restores_every_committed_mirror_when_commit_fails() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            app.multiselect(
                key="interface_plotly_topology_layer_action_layers"
            ).set_value([1]).run(timeout=30)
            assert list(app.exception) == []

            before_canonical = canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            )
            before_legacy = _legacy_session_snapshot(app.session_state)
            before_picker = _session_value(
                app.session_state,
                "element_settings_element_picker",
                None,
            )
            original_validator = pte.validate_topology_identity_integrity
            calls = 0

            def fail_main_commit(*args: Any, **kwargs: Any) -> None:
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise RuntimeError("forced main-interface commit failure")
                original_validator(*args, **kwargs)

            with patch.object(
                pte,
                "validate_topology_identity_integrity",
                side_effect=fail_main_commit,
            ):
                _button(app, "Duplicate Layers").click().run(timeout=30)

            assert calls >= 4
            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before_canonical
            assert _legacy_session_snapshot(app.session_state) == before_legacy
            assert _session_value(
                app.session_state,
                "element_settings_element_picker",
                None,
            ) == before_picker
            assert any(
                "previous topology was restored" in error.value
                for error in app.error
            )


@pytest.mark.parametrize(
    "action_label",
    [
        "Apply Visible Layers",
        "Add Directed Edges",
        "Remove Selected Elements",
        "Remove Selected Edges",
    ],
)
def test_microfragment_actions_restore_topology_and_staged_buffers_on_commit_failure(
    action_label: str,
) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            state = app.session_state["interface_plotly_topology_state"]
            agent_1, agent_2 = sorted(pte.visible_node_ids(state))
            app.multiselect(
                key="interface_plotly_topology_edge_sources"
            ).set_value([agent_1]).run(timeout=30)
            app.multiselect(
                key="interface_plotly_topology_edge_targets"
            ).set_value([agent_2]).run(timeout=30)
            _button(app, "Add Directed Edges").click().run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            assert list(app.exception) == []

            widget_buffers = {
                "interface_plotly_topology_visible_layers_widget": [1],
                "interface_plotly_topology_edge_sources": [agent_2],
                "interface_plotly_topology_edge_targets": [agent_1],
                "interface_plotly_topology_remove_elements": [agent_2],
                "interface_plotly_topology_remove_edges": [
                    f"{agent_1}->{agent_2}"
                ],
            }
            for key, value in widget_buffers.items():
                app.session_state[key] = deepcopy(value)
            app.run(timeout=30)
            assert list(app.exception) == []
            assert _button(app, action_label).disabled is False

            before_canonical = canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            )
            before_legacy = _legacy_session_snapshot(app.session_state)
            buffers_before = {
                key: deepcopy(app.session_state[key])
                for key in widget_buffers
            }
            original_validator = pte.validate_topology_identity_integrity
            calls = 0

            def fail_main_commit(*args: Any, **kwargs: Any) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("forced main-interface commit failure")
                original_validator(*args, **kwargs)

            with patch.object(
                pte,
                "validate_topology_identity_integrity",
                side_effect=fail_main_commit,
            ):
                _button(app, action_label).click().run(timeout=30)

            assert calls >= 2
            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
            ) == before_canonical
            assert _legacy_session_snapshot(app.session_state) == before_legacy
            assert {
                key: deepcopy(app.session_state[key])
                for key in widget_buffers
            } == buffers_before
            assert any(
                "previous topology was restored" in error.value
                for error in app.error
            )


def test_mid_mutator_failure_restores_canonical_mirrors_and_staged_buffers() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            agent_1, agent_2 = sorted(
                pte.visible_node_ids(
                    app.session_state["interface_plotly_topology_state"]
                )
            )
            source_key = "interface_plotly_topology_edge_sources"
            target_key = "interface_plotly_topology_edge_targets"
            app.multiselect(key=source_key).set_value([agent_1]).run(timeout=30)
            app.multiselect(key=target_key).set_value([agent_2]).run(timeout=30)

            before_canonical = canonical_toolbox_snapshot(
                deepcopy(app.session_state["interface_plotly_topology_state"])
            )
            before_legacy = _legacy_session_snapshot(app.session_state)
            buffers_before = {
                source_key: deepcopy(app.session_state[source_key]),
                target_key: deepcopy(app.session_state[target_key]),
            }

            def fail_midway(
                candidate: pte.TopologyEditorState,
                _source_ids: Any,
                _target_ids: Any,
            ) -> dict[str, Any]:
                candidate.layer_[0].nodes.pop()
                candidate.agent_descriptors["corrupt-agent"] = {"bad": True}
                raise RuntimeError("forced halfway mutator failure")

            with patch.object(
                pte,
                "batch_add_directed_edges",
                side_effect=fail_midway,
            ):
                _button(app, "Add Directed Edges").click().run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(app.session_state["interface_plotly_topology_state"])
            ) == before_canonical
            assert _legacy_session_snapshot(app.session_state) == before_legacy
            assert {
                source_key: deepcopy(app.session_state[source_key]),
                target_key: deepcopy(app.session_state[target_key]),
            } == buffers_before
            assert any("Topology action failed" in error.value for error in app.error)


def test_late_commit_failure_restores_changed_mirrors_and_removes_new_keys() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Agent Node").click().run(timeout=30)
            before_canonical = canonical_toolbox_snapshot(
                deepcopy(app.session_state["interface_plotly_topology_state"])
            )
            before_legacy = _legacy_session_snapshot(app.session_state)
            created_key = "contract_editor_buffer_created_during_commit"
            assert _session_value(app.session_state, created_key, None) is None

            def fail_after_mirrors_changed(
                session_state: Any,
                _valid_node_ids: set[str],
            ) -> None:
                session_state[created_key] = {"corrupt": True}
                session_state["element_settings_selected_element_id"] = "corrupt"
                raise RuntimeError("forced late commit failure")

            with patch.object(
                esc,
                "clear_orphaned_card_state",
                side_effect=fail_after_mirrors_changed,
            ):
                _button(app, "Add Agent Node").click().run(timeout=30)

            assert list(app.exception) == []
            assert canonical_toolbox_snapshot(
                deepcopy(app.session_state["interface_plotly_topology_state"])
            ) == before_canonical
            assert _legacy_session_snapshot(app.session_state) == before_legacy
            assert _session_value(app.session_state, created_key, None) is None
            assert any(
                "previous topology was restored" in error.value
                for error in app.error
            )


def test_layer_action_fragment_prunes_stale_layer_ids_before_render() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            _button(app, "Add Layer").click().run(timeout=30)
            _button(app, "Add Layer").click().run(timeout=30)
            selection_key = "interface_plotly_topology_layer_action_layers"
            app.multiselect(key=selection_key).set_value([1]).run(timeout=30)
            candidate = deepcopy(
                app.session_state["interface_plotly_topology_state"]
            )
            pte.batch_remove_layers(candidate, [1])
            app.session_state["interface_plotly_topology_state"] = candidate
            app.session_state["layer_"] = [
                layer
                for layer in app.session_state["layer_"]
                if int(layer.layer_id) != 1
            ]
            app.session_state["active_layer_idx"] = 0
            state_before = canonical_toolbox_snapshot(
                deepcopy(candidate)
            )

            app.run(timeout=30)

            assert list(app.exception) == []
            assert app.session_state[selection_key] == []
            assert app.multiselect(key=selection_key).value == []
            assert _button(app, "Duplicate Layers").disabled is True
            assert _button(app, "Swap Contents").disabled is True
            assert _button(app, "Remove Layers").disabled is True
            assert canonical_toolbox_snapshot(
                deepcopy(app.session_state["interface_plotly_topology_state"])
            ) == state_before


def test_large_import_then_add_cluster_remains_readable_and_stable() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        with patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        ):
            app = AppTest.from_file(str(app_path), default_timeout=30).run(
                timeout=30
            )
            layout = build_isolated_import_layout(
                [
                    {
                        "element_id": f"agent-{index:03d}",
                        "element_type": "agent",
                        "label": f"Agent {index}",
                    }
                    for index in range(405)
                ]
            )
            state = pte.build_empty_topology_state()
            layer = state.layer_[0]
            hub_x, hub_y = layout["hub_position"]
            hub = pte.make_node(
                node_id="cluster-import__ui-large",
                kind=pte.NODE_CLUSTER,
                layer_id=1,
                label="Imported Cluster",
                x=hub_x,
                y=hub_y,
            )
            layer.nodes.append(hub)
            layer.cluster_membership[hub.id] = set()
            for spec in layout["node_specs"]:
                child = pte.make_node(
                    node_id=spec["element_id"],
                    kind=pte.NODE_AGENT,
                    layer_id=1,
                    label=spec["label"],
                    x=spec["x"],
                    y=spec["y"],
                )
                child.data["cluster_parent_id"] = hub.id
                layer.nodes.append(child)
                layer.cluster_membership[hub.id].add(child.id)
                layer.edges.append(
                    pte.make_edge(
                        hub.id,
                        child.id,
                        pte.EDGE_CLUSTER_MEMBERSHIP,
                    )
                )
            pte.normalize_topology_editor_state(state)
            state.visible_layer_ids = {1}
            app.session_state["layer_"] = pte.to_layer_containers(state)
            app.session_state["active_layer_idx"] = 0
            app.session_state["agent_descriptors"] = deepcopy(
                state.agent_descriptors
            )
            app.session_state["generator_descriptors"] = {}
            app.session_state["interface_plotly_topology_state"] = deepcopy(
                state
            )
            app.session_state[
                "interface_plotly_topology_visible_layers_widget"
            ] = [1]
            app.run(timeout=30)
            assert list(app.exception) == []

            _button(app, "Add Agent Cluster").click().run(timeout=30)

            assert list(app.exception) == []
            rendered = app.session_state["interface_plotly_topology_state"]
            clusters = [
                node
                for node in pte.all_nodes(rendered)
                if pte.node_kind(node) == pte.NODE_CLUSTER
            ]
            added = next(node for node in clusters if node.id != hub.id)
            distance = math.hypot(
                pte.node_xy(added)[0] - hub_x,
                pte.node_xy(added)[1] - hub_y,
            )
            bounds = pte._scene_bounds(rendered)
            assert distance < 20.0
            assert bounds[1] - bounds[0] < 25.0
            assert bounds[3] - bounds[2] < 25.0
            assert (bounds[1] - bounds[0]) == pytest.approx(
                bounds[3] - bounds[2]
            )
            figure = pte.build_topology_figure(rendered)
            assert float(figure.layout.scene.aspectratio.x) == pytest.approx(
                float(figure.layout.scene.aspectratio.y)
            )
            assert pte.agent_node_count(rendered) == 410

            positions_before = {
                node.id: pte.node_xy(node)
                for node in pte.all_nodes(rendered)
            }
            app.run(timeout=30)
            rerendered = app.session_state["interface_plotly_topology_state"]
            assert {
                node.id: pte.node_xy(node)
                for node in pte.all_nodes(rerendered)
            } == positions_before
