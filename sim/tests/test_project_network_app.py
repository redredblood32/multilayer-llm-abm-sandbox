from __future__ import annotations

import os
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.runtime import (
    simulation_engine_v1_active_dev as simulation_engine_module,
)
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV
from simulation_engine.sub_agents.agent_prompt_design import (
    LEGACY_AGENT_PROMPT_FIELDS,
)
from tests.test_pre_simulation_project_reader import _make_project


class ProjectNetworkAppTests(unittest.TestCase):
    def test_workspace_layout_uses_natural_stretching_and_wide_abm_cards(
        self,
    ) -> None:
        interface_source = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        ).read_text(encoding="utf-8")
        grid_source = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "abm_grid_design_section.py"
        ).read_text(encoding="utf-8")

        workspace_css = interface_source.split(
            ".st-key-topology_workspace", 1
        )[1].split("</style>", 1)[0]
        self.assertIn("align-items: stretch", workspace_css)
        self.assertIn(".st-key-topology_toolbox_card", workspace_css)
        self.assertIn(".st-key-abm_parameters_card", workspace_css)
        self.assertNotIn("overflow", workspace_css)
        self.assertNotIn("vh", workspace_css)
        self.assertIn("[3, 6, 5]", interface_source)

        for save_label in (
            "Save agent settings",
            "Save generator settings",
            "Save shared settings",
        ):
            button_start = interface_source.index(f'"{save_label}"')
            button_source = interface_source[button_start : button_start + 180]
            self.assertIn('type="primary"', button_source)
            self.assertIn('width="stretch"', button_source)

        self.assertIn("[0.8, 1.15, 1.45]", grid_source)
        self.assertIn('key="abm_parameters_card"', grid_source)
        self.assertIn('key="abm_spawn_card"', grid_source)
        self.assertIn('key="abm_color_card"', grid_source)
        self.assertIn('layout="stacked"', grid_source)

    def test_fresh_session_has_no_phantom_layer_until_add_layer(self) -> None:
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
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertEqual(app.session_state["layer_"], [])
                state = app.session_state["interface_plotly_topology_state"]
                self.assertEqual(state.layer_, [])
                self.assertIn(
                    "No topology layers yet · add a layer in the Toolbox to begin.",
                    [message.value for message in app.caption],
                )

                next(
                    button
                    for button in app.button
                    if button.label == "Add Layer"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertEqual(len(app.session_state["layer_"]), 1)
                self.assertEqual(app.session_state["layer_"][0].layer_id, 1)
                state = app.session_state["interface_plotly_topology_state"]
                self.assertEqual(len(state.layer_), 1)
                self.assertEqual(state.layer_[0].nodes, [])
                self.assertNotIn(
                    "No topology layers yet · add a layer in the Toolbox to begin.",
                    [message.value for message in app.caption],
                )
                figure = pte.build_topology_figure(state)
                self.assertIn(
                    "Layer 1 plane",
                    [str(trace.name) for trace in figure.data],
                )

                diagram_toggle = app.toggle(
                    key="topology_sequence_diagram_view"
                )
                self.assertFalse(diagram_toggle.value)
                diagram_toggle.set_value(True).run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertTrue(
                    app.session_state["topology_sequence_diagram_view"]
                )
                app.toggle(
                    key="topology_sequence_diagram_view"
                ).set_value(False).run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertFalse(
                    app.session_state["topology_sequence_diagram_view"]
                )

                standalone_default = pte.build_default_state()
                self.assertEqual(len(standalone_default.layer_), 1)
                self.assertEqual(standalone_default.layer_[0].layer_id, 1)

    def test_sequence_toggle_preserves_complex_plotly_topology_state(self) -> None:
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
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)

                state = pte.build_empty_topology_state()
                for _ in range(6):
                    pte.add_layer(state)
                nodes = [
                    pte.add_node(
                        state,
                        layer_id=layer_id,
                        kind=(
                            pte.NODE_AGENT
                            if layer_id % 2
                            else pte.NODE_GENERATOR
                        ),
                        label=f"Layer {layer_id} element",
                    )
                    for layer_id in range(1, 8)
                ]
                for source, target in zip(nodes, nodes[1:]):
                    pte.add_directed_edge(state, source.id, target.id)
                pte.add_directed_edge(state, nodes[-1].id, nodes[0].id)
                cluster_one = pte.add_cluster(
                    state,
                    layer_id=1,
                    agent_count=8,
                )
                cluster_two = pte.add_cluster(
                    state,
                    layer_id=2,
                    agent_count=8,
                )
                layer_one = pte.get_layer(state, 1)
                layer_two = pte.get_layer(state, 2)
                cluster_one_children = sorted(
                    layer_one.cluster_membership[cluster_one.id]
                )
                cluster_two_children = sorted(
                    layer_two.cluster_membership[cluster_two.id]
                )
                for source_id in cluster_one_children:
                    for target_id in cluster_two_children:
                        layer_one.edges.append(
                            pte.make_edge(
                                source_id,
                                target_id,
                                pte.EDGE_CROSS_LAYER,
                            )
                        )
                        layer_two.edges.append(
                            pte.make_edge(
                                target_id,
                                source_id,
                                pte.EDGE_CROSS_LAYER,
                            )
                        )
                state.visible_layer_ids = {1, 2}
                state.selected_element_id = nodes[0].id

                source_layers = pte.to_layer_containers(state)
                cross_edges = [
                    deepcopy(edge)
                    for layer in source_layers
                    for edge in layer.edges
                    if pte.edge_kind(edge) == pte.EDGE_CROSS_LAYER
                ]
                for layer in source_layers:
                    layer.edges = [
                        edge
                        for edge in layer.edges
                        if pte.edge_kind(edge) != pte.EDGE_CROSS_LAYER
                    ]
                synthetic_layers = [
                    pte.layer_container(
                        layer_id=8 + index,
                        layer_kind="cross_layer_synthetic",
                        layer_key=f"cross_fixture_{index}",
                        layer_label=f"Cross fixture {index}",
                        edges=[edge],
                    )
                    for index, edge in enumerate(cross_edges)
                ]

                app.session_state["layer_"] = [
                    *source_layers,
                    *synthetic_layers,
                ]
                app.session_state["active_layer_idx"] = 0
                app.session_state["agent_descriptors"] = deepcopy(
                    state.agent_descriptors
                )
                app.session_state["generator_descriptors"] = deepcopy(
                    state.generator_descriptors
                )
                app.session_state["interface_plotly_topology_state"] = deepcopy(
                    state
                )
                app.session_state[
                    "interface_plotly_topology_visible_layers_widget"
                ] = [1, 2]
                app.run(timeout=30)

                def canonical_snapshot(value: pte.TopologyEditorState) -> dict:
                    return {
                        "render_signature": pte.topology_render_signature(
                            deepcopy(value)
                        ),
                        "positions": {
                            node.id: pte.node_xy(node)
                            for node in pte.all_nodes(value)
                        },
                        "visible_layer_ids": set(value.visible_layer_ids),
                        "collapsed_by_layer": deepcopy(
                            value.collapsed_by_layer
                        ),
                        "selected_element_id": value.selected_element_id,
                        "agent_descriptors": deepcopy(
                            value.agent_descriptors
                        ),
                        "generator_descriptors": deepcopy(
                            value.generator_descriptors
                        ),
                        "edge_metadata": {
                            (index, layer.layer_id, layer.layer_key): deepcopy(
                                layer.edge_metadata
                            )
                            for index, layer in enumerate(value.layer_)
                        },
                        "counts": (
                            len(value.layer_),
                            len(pte.all_nodes(value)),
                            len(pte.all_edges(value)),
                        ),
                    }

                def layer_snapshot(layers: list[pte.layer_container]) -> tuple:
                    return tuple(
                        (
                            layer.layer_id,
                            layer.layer_kind,
                            layer.layer_key,
                            tuple(
                                (node.id, pte.node_xy(node))
                                for node in layer.nodes
                            ),
                            tuple(
                                (
                                    edge.source,
                                    edge.target,
                                )
                                for edge in layer.edges
                            ),
                            deepcopy(layer.cluster_membership),
                            deepcopy(layer.edge_metadata),
                        )
                        for layer in layers
                    )

                before_state = deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
                before_layers = deepcopy(app.session_state["layer_"])
                before_snapshot = canonical_snapshot(before_state)
                before_layer_snapshot = layer_snapshot(before_layers)

                app.toggle(
                    key="topology_sequence_diagram_view"
                ).set_value(True).run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    app.selectbox(key="topology_sequence_diagram_scope").value,
                    "Auto overview",
                )

                app.selectbox(
                    key="topology_sequence_diagram_scope"
                ).select("Layer pair").run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertIn(
                    "Layer 1 ↔ Layer 2",
                    app.selectbox(key="topology_sequence_layer_pair").options,
                )

                app.selectbox(
                    key="topology_sequence_diagram_scope"
                ).select("Cluster pair").run(timeout=30)
                app.selectbox(key="topology_sequence_layer_pair").set_value(
                    (1, 2)
                ).run(timeout=30)
                owner_pair_widget = app.selectbox(
                    key="topology_sequence_owner_pair"
                )
                self.assertTrue(
                    any("Cluster" in option for option in owner_pair_widget.options)
                )
                owner_pair_widget.set_value(
                    (cluster_one.id, cluster_two.id)
                ).run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    len(
                        app.selectbox(
                            key="topology_sequence_page_cluster_pair"
                        ).options
                    ),
                    3,
                )
                app.session_state["topology_sequence_page_cluster_pair"] = 2
                app.run(timeout=30)
                self.assertEqual(
                    app.session_state["topology_sequence_page_cluster_pair"],
                    2,
                )

                app.selectbox(
                    key="topology_sequence_diagram_scope"
                ).select("Element").run(timeout=30)
                element_widget = app.selectbox(key="topology_sequence_element")
                element_label = next(
                    option
                    for option in element_widget.options
                    if option.endswith(cluster_one_children[0])
                )
                self.assertTrue(element_label)
                element_widget.set_value(cluster_one_children[0]).run(timeout=30)
                self.assertEqual(list(app.exception), [])

                app.toggle(
                    key="topology_sequence_diagram_view"
                ).set_value(False).run(timeout=30)
                self.assertEqual(list(app.exception), [])

                after_state = deepcopy(
                    app.session_state["interface_plotly_topology_state"]
                )
                after_layers = deepcopy(app.session_state["layer_"])
                self.assertEqual(
                    canonical_snapshot(after_state),
                    before_snapshot,
                )
                self.assertEqual(
                    layer_snapshot(after_layers),
                    before_layer_snapshot,
                )
                self.assertEqual(after_state.visible_layer_ids, {1, 2})
                self.assertEqual(after_state.selected_element_id, nodes[0].id)

    def test_generator_contract_editor_hides_backend_preview(self) -> None:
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
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Layer"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Generator Node"
                ).click().run(timeout=30)

                state = app.session_state["interface_plotly_topology_state"]
                generator_id = next(
                    node.id
                    for node in pte.all_nodes(state)
                    if pte.node_kind(node) == pte.NODE_GENERATOR
                )
                design_view = app.selectbox(
                    key=f"element_settings_view_{generator_id}"
                )
                self.assertEqual(design_view.value, "runtime_settings")
                design_view.select("design").run(timeout=30)
                design_view = app.selectbox(key=design_view.key)
                self.assertEqual(design_view.value, "design")
                self.assertEqual(
                    design_view.options,
                    ["Generator runtime", "Generator design"],
                )

                next(b for b in app.button if b.label == "Edit role").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(list(app.exception), [])
                text_area_labels = [text_area.label for text_area in app.text_area]
                for hidden_label in (
                    "Backend System Message",
                    "Terminology",
                    "Capabilities And Limits",
                    "Protocol Rules",
                    "Output Rules",
                    "Schema Example",
                    "Final Markdown Preview",
                ):
                    self.assertNotIn(hidden_label, text_area_labels)
                for editable_label in (
                    "Role",
                    "When to send",
                    "What to send",
                ):
                    self.assertTrue(
                        any(
                            editable_label in markdown.value
                            for markdown in app.markdown
                        )
                    )
                for legacy_label in ("Role / Context", "Profile", "Task"):
                    self.assertNotIn(legacy_label, text_area_labels)
                self.assertFalse(
                    any(
                        selectbox.label == "Edit Card"
                        for selectbox in app.selectbox
                    )
                )
                section_titles = [
                    markdown.value
                    for markdown in app.markdown
                    if markdown.value.startswith("**")
                    and any(
                        label in markdown.value
                        for label in (
                            "Role",
                            "When to send",
                            "What to send",
                        )
                    )
                ]
                self.assertEqual(
                    section_titles,
                    [
                        "**2. Role**",
                        "**3. When to send**",
                        "**4. What to send**",
                    ],
                )
                self.assertEqual(app.session_state["element_settings_selected_element_id"], generator_id)
                self.assertIn("Role", [item.label for item in app.text_area])
                self.assertFalse(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Save generator design"
                ).click().run(timeout=30)
                self.assertTrue(
                    any(
                        "Generator contract is incomplete" in error.value
                        and "Complete the required fields" in error.value
                        and "Role" in error.value
                        for error in app.error
                    )
                )
                self.assertFalse(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                app.run(timeout=30)

                generator_values = {
                    "Role": (
                        "Coordinate visible hazard notifications."
                    ),
                    "When to send": (
                        "Notify relevant reachable responders."
                    ),
                    "Message requirements": (
                        "Include hazard, severity, and recommended action."
                    ),
                }
                for label, value in generator_values.items():
                    if not any(
                        text_area.label == label
                        for text_area in app.text_area
                    ):
                        next(
                            button
                            for button in app.button
                            if button.label == ("Edit what to send" if label == "Message requirements" else f"Edit {label.lower()}")
                        ).click().run(timeout=30)
                    next(
                        text_area
                        for text_area in app.text_area
                        if text_area.label == label
                    ).input(value).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Save generator design"
                ).click().run(timeout=30)

                descriptor = app.session_state["generator_descriptors"][
                    generator_id
                ]
                self.assertEqual(
                    descriptor["contract_builder"]["schema_version"],
                    3,
                )
                self.assertNotIn("# Profile", descriptor["contract"])
                self.assertEqual(
                    [
                        line
                        for line in descriptor["contract"].splitlines()
                        if line.startswith("# ")
                    ],
                    ["# Prompt", "# Task"],
                )
                self.assertTrue(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                layer_form = app.session_state["layer_"][0].node_form[
                    generator_id
                ]
                topology_state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                topology_layer = pte.get_layer(topology_state, 1)
                for payload in (
                    layer_form,
                    topology_state.generator_descriptors[generator_id],
                    topology_layer.node_form[generator_id],
                ):
                    self.assertEqual(payload["contract"], descriptor["contract"])
                    self.assertEqual(
                        payload[cbh.BUILDER_STATE_KEY],
                        descriptor[cbh.BUILDER_STATE_KEY],
                    )
                    self.assertNotIn(esc.CARD_STATE_REGISTRY_KEY, payload)
                app.run(timeout=30)
                self.assertTrue(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                contract_before_settings_save = deepcopy(
                    app.session_state["generator_descriptors"][generator_id][
                        "contract"
                    ]
                )
                builder_before_settings_save = deepcopy(
                    app.session_state["generator_descriptors"][generator_id][
                        cbh.BUILDER_STATE_KEY
                    ]
                )
                next(b for b in app.button if b.label == "Edit identity").click().run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Public description"
                ).input("Regional generator identity.").run(timeout=30)
                next(b for b in app.button if b.label == "Save identity").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                app.selectbox(
                    key=f"element_settings_view_{generator_id}"
                ).select("runtime_settings").run(timeout=30)
                next(
                    checkbox
                    for checkbox in app.checkbox
                    if checkbox.label == "Generator is active"
                ).set_value(False).run(timeout=30)
                app.selectbox(
                    key=f"generator_abm_snapshot_access_{generator_id}"
                ).select("local").run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Save generator settings"
                ).click().run(timeout=30)
                descriptor_after_settings_save = app.session_state[
                    "generator_descriptors"
                ][generator_id]
                self.assertEqual(
                    descriptor_after_settings_save["contract"],
                    contract_before_settings_save,
                )
                self.assertEqual(
                    descriptor_after_settings_save[cbh.BUILDER_STATE_KEY],
                    builder_before_settings_save,
                )
                self.assertEqual(
                    descriptor_after_settings_save["narrative"],
                    "Regional generator identity.",
                )
                self.assertFalse(
                    descriptor_after_settings_save["element_active"]
                )
                self.assertEqual(
                    descriptor_after_settings_save["abm_snapshot_access"],
                    "local",
                )

    def test_imported_agent_contract_hydrates_all_card_sections_without_loss(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            imported_profile = {
                "active": True,
                "age": 42,
                "risk": 0.75,
                "tags": ["night_shift", "trained"],
            }
            imported_pathways = [
                {
                    "kind": "edge",
                    "source_var": "risk",
                    "target_var": "active",
                    "mechanism": "Risk affects whether action remains active.",
                    "group_size": 2,
                    "source": "fixture",
                },
                {
                    "kind": "pathway",
                    "variables": ["age", "risk", "active"],
                    "entries": [
                        {
                            "mechanism": "Experience changes risk interpretation.",
                            "confidence": 0.8,
                        }
                    ],
                    "group_size": 3,
                    "label": "experience chain",
                },
            ]
            imported_prompt = {
                "schema_version": "simulation_agent_prompt_design.v3",
                "task_planner_instructions": "Select A4 when action is due.",
                "responder_instructions": "Use only frozen visible evidence.",
                "authored_task": "Choose the current action.",
                "authored_items": [
                    {
                        "item_id": "A4",
                        "kind": "question",
                        "text": "Which current action will you take?",
                        "authored_subitem_ordinal": 3,
                        "outcome_contract": {
                            "mode": "catalogue",
                            "options": [
                                {"key": "ACT_NOW", "label": "Act now"},
                                {"key": "WAIT", "label": "Wait"},
                            ],
                        },
                    }
                ],
            }
            _make_project(
                project_root,
                1,
                standalone_nodes=[
                    {
                        "element_id": "agent-1",
                        "element_type": "agent",
                        "agent_type": "worker",
                        "label": "Worker 1",
                        "profile": imported_profile,
                        "pathways": imported_pathways,
                        "agent_prompt_design": imported_prompt,
                        "x": 100,
                        "y": 200,
                    }
                ],
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(temp_root / "matplotlib"),
                },
            ):
                app = AppTest.from_file(
                    str(app_path), default_timeout=30
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(timeout=30)
                picker = app.selectbox(key="element_settings_element_picker")
                agent_option = next(
                    option for option in picker.options if "/ Agent /" in option
                )
                picker.select(agent_option).run(timeout=30)
                agent_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                design_view = app.selectbox(
                    key=f"element_settings_view_{agent_id}"
                )
                self.assertEqual(design_view.value, "runtime_settings")
                design_view.select("design").run(timeout=30)
                design_view = app.selectbox(key=design_view.key)
                self.assertEqual(design_view.value, "design")
                self.assertEqual(
                    design_view.options,
                    ["Agent runtime", "Agent design"],
                )

                next(b for b in app.button if b.label == "Edit profile variables").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                registry = app.session_state[esc.CARD_STATE_REGISTRY_KEY]
                state = registry[agent_id]
                candidate = esc.agent_candidate_from_state(
                    state,
                    self_termination_access=False,
                )
                descriptor = app.session_state["agent_descriptors"][agent_id]
                self.assertEqual(candidate["profile"], descriptor["profile"])
                self.assertEqual(candidate["pathways"], descriptor["pathways"])
                self.assertEqual(
                    candidate["prompt_design"],
                    descriptor["agent_prompt_design"],
                )
                self.assertEqual(
                    {
                        row["name"]: row["value_type"]
                        for row in state["profile_rows"]
                    },
                    {
                        "age": "integer",
                        "active": "boolean",
                        "risk": "decimal",
                        "tags": "json",
                    },
                )
                self.assertEqual(
                    [row["kind"] for row in state["pathway_rows"]],
                    ["edge", "pathway"],
                )
                self.assertEqual(
                    state["authored_item_rows"][0]["item_id"], "A4"
                )
                self.assertEqual(
                    next(
                        selectbox
                        for selectbox in app.selectbox
                        if selectbox.label == "Data type"
                    ).value,
                    "boolean",
                )
                boolean_value = next(
                    selectbox
                    for selectbox in app.selectbox
                    if selectbox.label == "Boolean value"
                )
                self.assertTrue(boolean_value.value)
                self.assertEqual(boolean_value.options, ["True", "False"])
                self.assertFalse(
                    any(checkbox.label == "Value" for checkbox in app.checkbox)
                )
                boolean_value.select(False).run(timeout=30)
                self.assertFalse(
                    esc.profile_from_cards(
                        app.session_state[esc.CARD_STATE_REGISTRY_KEY][agent_id][
                            "profile_rows"
                        ]
                    )["active"]
                )
                next(
                    selectbox
                    for selectbox in app.selectbox
                    if selectbox.label == "Boolean value"
                ).select(True).run(timeout=30)
                self.assertTrue(
                    esc.profile_from_cards(
                        app.session_state[esc.CARD_STATE_REGISTRY_KEY][agent_id][
                            "profile_rows"
                        ]
                    )["active"]
                )
                app.run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    app.session_state[esc.CARD_STATE_REGISTRY_KEY][agent_id][
                        "authored_item_rows"
                    ],
                    state["authored_item_rows"],
                )

    def test_cluster_prompt_save_clears_legacy_agent_fields_everywhere(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            matplotlib_root = temp_root / "matplotlib"
            _make_project(
                project_root,
                1,
                standalone_nodes=[
                    {
                        "element_id": "agent-1",
                        "element_type": "agent",
                        "agent_type": "resident",
                        "label": "Resident 1",
                        "profile": {"age": 31, "tenure": 4},
                        "pathways": [
                            {
                                "kind": "edge",
                                "source_var": "tenure",
                                "target_var": "age",
                                "mechanism": "Tenure changes how experience is applied.",
                                "group_size": 2,
                                "source": "fixture",
                            }
                        ],
                        "x": 100,
                        "y": 200,
                    }
                ],
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(matplotlib_root),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(
                    timeout=30
                )

                layer = app.session_state["layer_"][0]
                cluster_id = next(
                    node.id
                    for node in layer.nodes
                    if node.id.startswith("cluster-import__")
                )
                profile_before = deepcopy(
                    app.session_state["agent_descriptors"]["agent-1"][
                        "profile"
                    ]
                )
                pathways_before = deepcopy(
                    app.session_state["agent_descriptors"]["agent-1"][
                        "pathways"
                    ]
                )
                app.session_state["agent_descriptors"]["agent-1"][
                    "contract"
                ] = "legacy contract"
                layer.node_form["agent-1"]["pipeline"] = {
                    "legacy": True
                }
                layer.cluster_form.setdefault(cluster_id, {})[
                    "prompt_static"
                ] = "legacy prompt"

                picker = app.selectbox(
                    key="element_settings_element_picker"
                )
                cluster_option = next(
                    option
                    for option in picker.options
                    if "/ Cluster /" in option
                )
                picker.select(cluster_option).run(timeout=30)
                cluster_view = app.selectbox(
                    key=f"element_settings_view_{cluster_id}"
                )
                self.assertEqual(cluster_view.value, "runtime_settings")
                cluster_view.select("design").run(timeout=30)
                cluster_view = app.selectbox(key=cluster_view.key)
                self.assertEqual(cluster_view.value, "design")
                next(b for b in app.button if b.label == "Edit tasks and behaviour").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Task context"
                ).input("Choose one action.").run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add task or question"
                ).click().run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Task or question text"
                ).input("Choose one action.").run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Behaviour instructions"
                ).input("Respond consistently with the profile.").run(
                    timeout=30
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Save tasks and behaviour draft"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Edit task selection rules"
                ).click().run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Task selection rules"
                ).input("Select the applicable work.").run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Save task-selection draft"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Publish design to child agents"
                ).click().run(timeout=30)
                self.assertTrue(
                    any(
                        "Published contract" in markdown.value
                        for markdown in app.markdown
                    )
                )
                app.run(timeout=30)
                self.assertTrue(
                    any(
                        "Published contract" in markdown.value
                        for markdown in app.markdown
                    )
                )

                self.assertEqual(list(app.exception), [])
                layer = app.session_state["layer_"][0]
                state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                for payload in (
                    app.session_state["agent_descriptors"]["agent-1"],
                    layer.node_form["agent-1"],
                    layer.cluster_form[cluster_id],
                    state.agent_descriptors["agent-1"],
                ):
                    self.assertTrue(
                        LEGACY_AGENT_PROMPT_FIELDS.isdisjoint(payload)
                    )
                self.assertEqual(
                    app.session_state["agent_descriptors"]["agent-1"][
                        "agent_prompt_design"
                    ]["authored_task"],
                    "Choose one action.",
                )
                published_prompt = app.session_state["agent_descriptors"][
                    "agent-1"
                ]["agent_prompt_design"]
                self.assertEqual(
                    layer.node_form["agent-1"]["agent_prompt_design"],
                    published_prompt,
                )
                self.assertEqual(
                    layer.cluster_form[cluster_id]["agent_prompt_design"],
                    published_prompt,
                )
                self.assertEqual(
                    state.agent_descriptors["agent-1"]["agent_prompt_design"],
                    published_prompt,
                )
                self.assertEqual(
                    app.session_state["agent_descriptors"]["agent-1"][
                        "profile"
                    ],
                    profile_before,
                )
                self.assertEqual(
                    app.session_state["agent_descriptors"]["agent-1"][
                        "pathways"
                    ],
                    pathways_before,
                )

    def test_cluster_settings_selection_survives_save_and_extra_rerun(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            matplotlib_root = temp_root / "matplotlib"
            isolated_layers = []
            for layer_index, agent_type in enumerate(("Employer", "Employee")):
                isolated_layers.append(
                    {
                        "meta": {
                            "kind": "isolated_layer_network",
                            "layer_key": f"fixture-{agent_type.lower()}",
                            "layer_label": agent_type,
                        },
                        "network": {
                            "clusters": [],
                            "standalone_nodes": [
                                {
                                    "element_id": f"agent-{layer_index}",
                                    "element_type": "agent",
                                    "agent_type": agent_type,
                                    "label": f"{agent_type} 1",
                                    "profile": {"cohort": agent_type},
                                    "pathways": [
                                        {
                                            "kind": "edge",
                                            "source_var": "cohort",
                                            "target_var": "decision",
                                            "mechanism": "Cohort frames the decision.",
                                            "group_size": 2,
                                            "fixture_layer": layer_index,
                                        }
                                    ],
                                    "agent_prompt_design": {
                                        "schema_version": "simulation_agent_prompt_design.v3",
                                        "task_planner_instructions": "Select A1.",
                                        "responder_instructions": "Use cohort evidence.",
                                        "authored_task": "Choose one response.",
                                        "authored_items": [
                                            {
                                                "item_id": "A1",
                                                "kind": "question",
                                                "text": "Choose one response.",
                                                "authored_subitem_ordinal": 1,
                                                "outcome_contract": {
                                                    "mode": "open_response",
                                                    "options": [
                                                        {
                                                            "key": "OPEN_RESPONSE",
                                                            "label": "Open response",
                                                        }
                                                    ],
                                                },
                                            }
                                        ],
                                    },
                                    "x": 100 + layer_index,
                                    "y": 200 + layer_index,
                                }
                            ],
                            "edges": [],
                        },
                    }
                )
            _make_project(
                project_root,
                1,
                isolated_layers=isolated_layers,
                publication_agent_count=2,
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(matplotlib_root),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(
                    timeout=30
                )

                picker = app.selectbox(key="element_settings_element_picker")
                target_option = next(
                    option
                    for option in picker.options
                    if "/ Cluster /" in option and "Employee" in option
                )
                picker.select(target_option).run(timeout=30)
                target_pair = app.session_state[
                    "element_settings_element_picker"
                ]
                target_layer_idx, target_cluster_id = target_pair
                target_layer = app.session_state["layer_"][target_layer_idx]
                target_child_id = next(
                    iter(target_layer.cluster_membership[target_cluster_id])
                )
                child_before = deepcopy(
                    app.session_state["agent_descriptors"][target_child_id]
                )

                app.selectbox(
                    key=f"element_settings_view_{target_cluster_id}"
                ).select("design").run(timeout=30)

                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Shared public description"
                ).input("Employee cluster narrative")
                next(
                    button
                    for button in app.button
                    if button.label == "Save shared identity"
                ).click().run(timeout=30)

                app.run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    app.session_state["layer_"][target_layer_idx]
                    .cluster_form[target_cluster_id]["narrative"],
                    "Employee cluster narrative",
                )
                self.assertEqual(
                    app.session_state["element_settings_element_picker"],
                    target_pair,
                )
                self.assertEqual(
                    app.selectbox(key="element_settings_element_picker").value,
                    target_pair,
                )
                self.assertEqual(
                    app.session_state["element_settings_selected_layer_idx"],
                    target_layer_idx,
                )
                self.assertEqual(
                    app.session_state["element_settings_selected_element_id"],
                    target_cluster_id,
                )
                self.assertEqual(
                    app.session_state[
                        "interface_plotly_topology_selected_element"
                    ],
                    target_cluster_id,
                )
                self.assertEqual(
                    app.session_state[
                        "interface_plotly_topology_state"
                    ].selected_element_id,
                    target_cluster_id,
                )
                child_after = app.session_state["agent_descriptors"][
                    target_child_id
                ]
                for preserved_field in (
                    "profile",
                    "pathways",
                    "agent_prompt_design",
                ):
                    self.assertEqual(
                        child_after[preserved_field],
                        child_before[preserved_field],
                    )

    def test_imported_shared_child_identity_populates_cluster_head(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            shared_narrative = "Residents sharing one public simulation identity."
            _make_project(
                project_root,
                1,
                standalone_nodes=[
                    {
                        "element_id": f"agent-{index}",
                        "element_type": "agent",
                        "agent_type": "resident",
                        "label": f"Resident {index}",
                        "narrative": shared_narrative,
                        "profile": {"fixture_index": index},
                        "pathways": None,
                        "x": 100 + index,
                        "y": 200 + index,
                    }
                    for index in range(2)
                ],
                publication_agent_count=2,
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(temp_root / "matplotlib"),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(
                    timeout=30
                )

                picker = app.selectbox(key="element_settings_element_picker")
                cluster_option = next(
                    option for option in picker.options if "/ Cluster /" in option
                )
                picker.select(cluster_option).run(timeout=30)
                cluster_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                app.selectbox(
                    key=f"element_settings_view_{cluster_id}"
                ).select("design").run(timeout=30)

                self.assertEqual(
                    next(
                        field
                        for field in app.text_input
                        if field.label == "Shared agent role"
                    ).value,
                    "resident",
                )
                self.assertEqual(
                    next(
                        field
                        for field in app.text_area
                        if field.label == "Shared public description"
                    ).value,
                    shared_narrative,
                )
                self.assertFalse(
                    any(
                        "Needs attention" in markdown.value
                        for markdown in app.markdown
                    )
                )
                self.assertEqual(list(app.exception), [])

    def test_saved_child_identity_populates_cluster_head_with_empty_siblings(
        self,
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
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Add Layer"
                ).click().run(timeout=30)
                app.number_input(
                    key="interface_plotly_topology_cluster_agent_count"
                ).set_value(2).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Cluster"
                ).click().run(timeout=30)

                picker = app.selectbox(key="element_settings_element_picker")
                agent_option = next(
                    option for option in picker.options if "/ Agent /" in option
                )
                picker.select(agent_option).run(timeout=30)
                agent_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                app.selectbox(
                    key=f"element_settings_view_{agent_id}"
                ).select("design").run(timeout=30)
                next(
                    field
                    for field in app.text_input
                    if field.label == "Agent role"
                ).input("resident")
                next(
                    field
                    for field in app.text_area
                    if field.label == "Public description"
                ).input("Resident child identity")
                next(
                    button
                    for button in app.button
                    if button.label == "Save identity"
                ).click().run(timeout=30)

                picker = app.selectbox(key="element_settings_element_picker")
                cluster_option = next(
                    option for option in picker.options if "/ Cluster /" in option
                )
                picker.select(cluster_option).run(timeout=30)
                cluster_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                app.selectbox(
                    key=f"element_settings_view_{cluster_id}"
                ).select("design").run(timeout=30)

                self.assertEqual(
                    next(
                        field
                        for field in app.text_input
                        if field.label == "Shared agent role"
                    ).value,
                    "resident",
                )
                self.assertEqual(
                    next(
                        field
                        for field in app.text_area
                        if field.label == "Shared public description"
                    ).value,
                    "Resident child identity",
                )
                self.assertFalse(
                    any(
                        "Needs attention" in markdown.value
                        for markdown in app.markdown
                    )
                )
                self.assertEqual(list(app.exception), [])

    def test_cluster_identity_conflicts_warn_and_resolve_through_cluster_save(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            shared_narrative = "Shared resident identity."
            _make_project(
                project_root,
                1,
                standalone_nodes=[
                    {
                        "element_id": f"agent-{index}",
                        "element_type": "agent",
                        "agent_type": "resident",
                        "label": f"Resident {index}",
                        "narrative": shared_narrative,
                        "profile": {"fixture_index": index},
                        "pathways": None,
                        "x": 100 + index,
                        "y": 200 + index,
                    }
                    for index in range(2)
                ],
                publication_agent_count=2,
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(temp_root / "matplotlib"),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(
                    timeout=30
                )

                picker = app.selectbox(key="element_settings_element_picker")
                cluster_option = next(
                    option for option in picker.options if "/ Cluster /" in option
                )
                picker.select(cluster_option).run(timeout=30)
                layer = app.session_state["layer_"][0]
                cluster_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                app.selectbox(
                    key=f"element_settings_view_{cluster_id}"
                ).select("design").run(timeout=30)
                child_ids = sorted(layer.cluster_membership[cluster_id])

                def set_child_identity(
                    child_id: str,
                    *,
                    agent_type: str,
                    narrative: str,
                ) -> None:
                    for store in (
                        app.session_state["agent_descriptors"],
                        layer.node_form,
                    ):
                        store[child_id] = {
                            **dict(store[child_id]),
                            "agent_type": agent_type,
                            "narrative": narrative,
                        }

                set_child_identity(
                    child_ids[1],
                    agent_type="responder",
                    narrative=shared_narrative,
                )
                app.run(timeout=30)
                self.assertEqual(
                    next(
                        field
                        for field in app.text_input
                        if field.label == "Shared agent role"
                    ).value,
                    "",
                )
                self.assertEqual(
                    next(
                        field
                        for field in app.text_area
                        if field.label == "Shared public description"
                    ).value,
                    shared_narrative,
                )
                self.assertIn(
                    "Multiple Agent roles exist",
                    " ".join(caption.value for caption in app.caption),
                )

                set_child_identity(
                    child_ids[1],
                    agent_type="resident",
                    narrative="Distinct responder identity.",
                )
                app.run(timeout=30)
                self.assertEqual(
                    next(
                        field
                        for field in app.text_input
                        if field.label == "Shared agent role"
                    ).value,
                    "resident",
                )
                self.assertEqual(
                    next(
                        field
                        for field in app.text_area
                        if field.label == "Shared public description"
                    ).value,
                    "",
                )
                self.assertIn(
                    "Multiple Public descriptions exist",
                    " ".join(caption.value for caption in app.caption),
                )

                set_child_identity(
                    child_ids[1],
                    agent_type="responder",
                    narrative="Distinct responder identity.",
                )
                app.run(timeout=30)
                self.assertTrue(
                    any(
                        "Needs attention" in markdown.value
                        for markdown in app.markdown
                    )
                )
                self.assertIn(
                    "Multiple Agent roles and Public descriptions exist",
                    " ".join(caption.value for caption in app.caption),
                )

                next(
                    field
                    for field in app.text_input
                    if field.label == "Shared agent role"
                ).input("shared_resident")
                next(
                    field
                    for field in app.text_area
                    if field.label == "Shared public description"
                ).input("Resolved shared identity.")
                next(
                    button
                    for button in app.button
                    if button.label == "Save shared identity"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                for child_id in child_ids:
                    self.assertEqual(
                        app.session_state["agent_descriptors"][child_id][
                            "agent_type"
                        ],
                        "shared_resident",
                    )
                    self.assertEqual(
                        app.session_state["agent_descriptors"][child_id][
                            "narrative"
                        ],
                        "Resolved shared identity.",
                    )
                self.assertFalse(
                    any(
                        "Needs attention" in markdown.value
                        for markdown in app.markdown
                    )
                )

    def test_element_settings_buttons_examples_and_agent_saved_badge(self) -> None:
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
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Add Layer"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Node"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Generator Node"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Cluster"
                ).click().run(timeout=30)

                state = app.session_state["interface_plotly_topology_state"]
                clustered_agent_ids = {
                    child_id
                    for layer in state.layer_
                    for child_ids in layer.cluster_membership.values()
                    for child_id in child_ids
                }
                agent_id = next(
                    node.id
                    for node in pte.all_nodes(state)
                    if pte.node_kind(node) == pte.NODE_AGENT
                    and node.id not in clustered_agent_ids
                )
                picker = app.selectbox(key="element_settings_element_picker")
                self.assertIn("synchronized", picker.help)
                agent_option = next(
                    option
                    for option in picker.options
                    if "/ Agent /" in option
                )
                picker.select(agent_option).run(timeout=30)
                settings_view = app.selectbox(
                    key=f"element_settings_view_{agent_id}"
                )
                self.assertEqual(settings_view.value, "runtime_settings")
                settings_view.select("design").run(timeout=30)
                settings_view = app.selectbox(key=settings_view.key)
                self.assertEqual(settings_view.value, "design")
                self.assertEqual(
                    settings_view.options,
                    ["Agent runtime", "Agent design"],
                )
                self.assertIn("authored data and instructions", settings_view.help)
                self.assertFalse(
                    any(
                        selectbox.label == "Edit Card"
                        for selectbox in app.selectbox
                    )
                )
                section_titles = [
                    markdown.value
                    for markdown in app.markdown
                    if markdown.value.startswith("**")
                    and any(
                        label in markdown.value
                        for label in (
                            "Profile variables",
                            "Variable relationships",
                            "Tasks and outcomes",
                            "Behaviour instructions",
                            "Task selection rules",
                        )
                    )
                ]
                self.assertEqual(
                    section_titles,
                    [
                        "**2. Profile variables**",
                        "**3. Variable relationships**",
                        "**4. Tasks and outcomes**",
                        "**5. Behaviour instructions**",
                        "**6. Task selection rules**",
                    ],
                )
                next(b for b in app.button if b.label == "Edit profile variables").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                button_labels = [button.label for button in app.button]
                self.assertLess(
                    button_labels.index("Add variable"),
                    button_labels.index("Save agent design"),
                )
                self.assertFalse(
                    any(checkbox.label == "Value" for checkbox in app.checkbox)
                )

                next(b for b in app.button if b.label == "Edit identity").click().run(timeout=30)
                self.assertIn(
                    "Stable role category",
                    next(
                        field
                        for field in app.text_input
                        if field.label == "Agent role"
                    ).help,
                )
                self.assertIn(
                    "Riverside Logistics",
                    next(
                        field
                        for field in app.text_area
                        if field.label == "Public description"
                    ).placeholder,
                )
                settings_view.select("runtime_settings").run(timeout=30)
                agent_save = next(
                    button
                    for button in app.button
                    if button.label == "Save agent settings"
                )
                self.assertEqual(agent_save.proto.type, "primary")
                app.selectbox(
                    key=f"element_settings_view_{agent_id}"
                ).select("design").run(timeout=30)
                self.assertNotIn(
                    "agent_prompt_design",
                    app.session_state["agent_descriptors"][agent_id],
                )
                self.assertFalse(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                descriptor_before_invalid_save = deepcopy(
                    app.session_state["agent_descriptors"][agent_id]
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Save agent design"
                ).click().run(timeout=30)
                self.assertEqual(
                    app.session_state["agent_descriptors"][agent_id],
                    descriptor_before_invalid_save,
                )
                self.assertTrue(
                    any(
                        "Agent prompt design is incomplete" in error.value
                        for error in app.error
                    )
                )

                next(
                    button
                    for button in app.button
                    if button.label == "Add variable"
                ).click().run(timeout=30)
                next(
                    text_input
                    for text_input in app.text_input
                    if text_input.label == "Variable name"
                ).input("role").run(timeout=30)
                next(
                    text_input
                    for text_input in app.text_input
                    if text_input.label == "Value"
                ).input("field_agent").run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Edit tasks and outcomes"
                ).click().run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Task context"
                ).input(
                    "Choose one action for the current tick."
                ).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add task or question"
                ).click().run(timeout=30)
                next(
                    selectbox
                    for selectbox in app.selectbox
                    if selectbox.label == "Type"
                ).select("task").run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Task or question text"
                ).input("Choose one action for the current tick.").run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Edit behaviour instructions"
                ).click().run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Behaviour instructions"
                ).input(
                    "Use the profile and current evidence; state uncertainty."
                ).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Edit task selection rules"
                ).click().run(timeout=30)
                next(
                    text_area
                    for text_area in app.text_area
                    if text_area.label == "Task selection rules"
                ).input(
                    "Select A1 when the current tick requires a decision."
                ).run(timeout=30)

                picker = app.selectbox(key="element_settings_element_picker")
                generator_option = next(
                    option
                    for option in picker.options
                    if "/ Generator /" in option
                )
                picker.select(generator_option).run(timeout=30)
                app.selectbox(key="element_settings_element_picker").select(
                    agent_option
                ).run(timeout=30)
                self.assertEqual(
                    app.selectbox(
                        key=f"element_settings_view_{agent_id}"
                    ).value,
                    "design",
                )
                self.assertEqual(
                    next(
                        text_area
                        for text_area in app.text_area
                        if text_area.label == "Task selection rules"
                    ).value,
                    "Select A1 when the current tick requires a decision.",
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Save agent design"
                ).click().run(timeout=30)
                self.assertTrue(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                app.run(timeout=30)
                self.assertTrue(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                self.assertEqual(
                    app.session_state["agent_descriptors"][agent_id]["profile"],
                    {"role": "field_agent"},
                )
                descriptor = app.session_state["agent_descriptors"][agent_id]
                layer = next(
                    layer
                    for layer in app.session_state["layer_"]
                    if agent_id in layer.node_form
                )
                topology_state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                topology_node = pte.get_node(topology_state, agent_id)
                topology_layer = pte.get_layer(
                    topology_state, pte.node_layer_id(topology_node)
                )
                for payload in (
                    layer.node_form[agent_id],
                    topology_state.agent_descriptors[agent_id],
                    topology_layer.node_form[agent_id],
                ):
                    self.assertEqual(payload["profile"], descriptor["profile"])
                    self.assertEqual(payload["pathways"], descriptor["pathways"])
                    self.assertEqual(
                        payload["agent_prompt_design"],
                        descriptor["agent_prompt_design"],
                    )
                    self.assertNotIn(esc.CARD_STATE_REGISTRY_KEY, payload)

                picker = app.selectbox(key="element_settings_element_picker")
                generator_option = next(
                    option
                    for option in picker.options
                    if "/ Generator /" in option
                )
                picker.select(generator_option).run(timeout=30)
                generator_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                app.selectbox(
                    key=f"element_settings_view_{generator_id}"
                ).select("runtime_settings").run(timeout=30)
                generator_save = next(
                    button
                    for button in app.button
                    if button.label == "Save generator settings"
                )
                self.assertEqual(generator_save.proto.type, "primary")

                picker = app.selectbox(key="element_settings_element_picker")
                cluster_option = next(
                    option
                    for option in picker.options
                    if "/ Cluster /" in option
                )
                picker.select(cluster_option).run(timeout=30)
                cluster_id = app.session_state[
                    "element_settings_selected_element_id"
                ]
                app.selectbox(
                    key=f"element_settings_view_{cluster_id}"
                ).select("runtime_settings").run(timeout=30)
                cluster_save = next(
                    button
                    for button in app.button
                    if button.label == "Save shared settings"
                )
                self.assertEqual(cluster_save.proto.type, "primary")
                # Runtime settings are shared. The profile editor is not
                # mounted here, and saving must preserve individual profiles.
                self.assertFalse(any(b.label == "Add variable" for b in app.button))
                layer = app.session_state["layer_"][0]
                members = layer.cluster_membership[cluster_id]
                self.assertTrue(members)
                def individual_inputs():
                    descriptors = app.session_state["agent_descriptors"]
                    return {member: {key: deepcopy(descriptors[member].get(key))
                                     for key in ("profile", "pathways")}
                            for member in members}
                before = individual_inputs()
                cluster_save.click().run(timeout=30)
                self.assertEqual(individual_inputs(), before)
                self.assertEqual(list(app.exception), [])

    def test_saved_contract_badge_excludes_unsupported_and_migrated_generator(
        self,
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
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Add Layer"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Generator Node"
                ).click().run(timeout=30)
                state = app.session_state["interface_plotly_topology_state"]
                generator_id = next(
                    node.id
                    for node in pte.all_nodes(state)
                    if pte.node_kind(node) == pte.NODE_GENERATOR
                )

                def apply_unsaved_contract(contract: str) -> None:
                    descriptor = app.session_state["generator_descriptors"][
                        generator_id
                    ]
                    descriptor["contract"] = contract
                    descriptor.pop(cbh.BUILDER_STATE_KEY, None)
                    form_data = app.session_state["layer_"][0].node_form[
                        generator_id
                    ]
                    form_data["contract"] = contract
                    form_data.pop(cbh.BUILDER_STATE_KEY, None)

                    topology_state = app.session_state[
                        "interface_plotly_topology_state"
                    ]
                    topology_state.generator_descriptors[generator_id][
                        "contract"
                    ] = contract
                    topology_state.generator_descriptors[generator_id].pop(
                        cbh.BUILDER_STATE_KEY,
                        None,
                    )
                    topology_form = pte.get_layer(
                        topology_state,
                        1,
                    ).node_form[generator_id]
                    topology_form["contract"] = contract
                    topology_form.pop(cbh.BUILDER_STATE_KEY, None)
                    app.session_state[
                        "interface_plotly_topology_state"
                    ] = topology_state
                    app.session_state[
                        f"element_settings_view_{generator_id}"
                    ] = "design"
                    app.run(timeout=30)

                apply_unsaved_contract("Unsupported free-form markdown")
                self.assertTrue(
                    any(
                        button.label == "Replace With Canonical Contract"
                        for button in app.button
                    )
                )
                self.assertFalse(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )

                apply_unsaved_contract(
                    cbh._compile_legacy_generator_markdown(
                        "Coordinate hazards.",
                        "Be concise.",
                        "Warn responders.",
                    )
                )
                self.assertTrue(
                    any(
                        "Review imported contract" in warning.value
                        for warning in app.warning
                    )
                )
                self.assertFalse(
                    any("Saved contract" in markdown.value for markdown in app.markdown)
                )
                self.assertEqual(list(app.exception), [])

    def test_imported_population_continues_ids_and_uses_toolbox_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            matplotlib_root = temp_root / "matplotlib"
            isolated_layers = []
            for layer_number in (1, 2):
                offset = (layer_number - 1) * 15
                isolated_layers.append(
                    {
                        "meta": {
                            "kind": "isolated_layer_network",
                            "layer_key": f"fixture-layer-{layer_number}",
                            "layer_label": f"Fixture Layer {layer_number}",
                        },
                        "network": {
                            "clusters": [],
                            "standalone_nodes": [
                                {
                                    "element_id": f"agent-{index}",
                                    "element_type": "agent",
                                    "agent_type": "fixture",
                                    "label": f"Imported Agent {index}",
                                    "profile": {
                                        "fixture_index": index,
                                        "cohort": layer_number,
                                    },
                                    "pathways": [
                                        {
                                            "kind": "edge",
                                            "source_var": "fixture_index",
                                            "target_var": "cohort",
                                            "reasoning": f"path-{index}",
                                        }
                                    ],
                                    "x": 400 + index,
                                    "y": 800 + index,
                                }
                                for index in range(offset, offset + 15)
                            ],
                            "edges": [],
                        },
                    }
                )
            _make_project(
                project_root,
                1,
                isolated_layers=isolated_layers,
                publication_agent_count=30,
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(matplotlib_root),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                state = app.session_state["interface_plotly_topology_state"]
                self.assertEqual(pte.agent_node_count(state), 30)
                self.assertEqual(pte.next_agent_id_preview(state), "agent-30")
                self.assertEqual(
                    app.session_state["loaded_project_network_source"][
                        "agent_count"
                    ],
                    30,
                )
                expected_layer_options = ["Layer: 1", "Layer: 2"]
                self.assertEqual(
                    app.multiselect(
                        key="interface_plotly_topology_visible_layers_widget"
                    ).options,
                    expected_layer_options,
                )
                self.assertEqual(
                    app.multiselect(
                        key="interface_plotly_topology_layer_action_layers"
                    ).options,
                    expected_layer_options,
                )
                self.assertEqual(
                    app.selectbox(
                        key="interface_plotly_topology_add_layer_target"
                    ).options,
                    expected_layer_options,
                )

                figure = pte.build_topology_figure(state)
                layer_label_traces = [
                    trace
                    for trace in figure.data
                    if trace.type == "scatter3d"
                    and str(trace.name).endswith(" label")
                ]
                self.assertEqual(
                    [str(list(trace.text)[0]) for trace in layer_label_traces],
                    expected_layer_options,
                )
                self.assertEqual(
                    [
                        str(list(trace.hovertext)[0])
                        for trace in layer_label_traces
                    ],
                    expected_layer_options,
                )
                self.assertEqual(
                    [layer.layer_label for layer in state.layer_],
                    ["Fixture Layer 1", "Fixture Layer 2"],
                )
                self.assertEqual(
                    [layer.layer_key for layer in state.layer_],
                    ["fixture-layer-1", "fixture-layer-2"],
                )

                for layer in state.layer_:
                    imported_cluster = next(
                        node
                        for node in layer.nodes
                        if node.id.startswith("cluster-import__")
                    )
                    hub_x, hub_y = pte.node_xy(imported_cluster)
                    children = pte.child_agents_for_cluster(
                        state,
                        imported_cluster.id,
                    )
                    self.assertEqual(len(children), 15)
                    for child in children:
                        child_x, child_y = pte.node_xy(child)
                        self.assertAlmostEqual(
                            math.hypot(child_x - hub_x, child_y - hub_y),
                            pte.DEFAULT_CLUSTER_RADIUS,
                            places=9,
                        )

                target = app.selectbox(
                    key="interface_plotly_topology_add_layer_target"
                )
                target.select(1).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Cluster"
                ).click().run(timeout=30)
                app.selectbox(
                    key="interface_plotly_topology_add_layer_target"
                ).select(2).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Cluster"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                state = app.session_state["interface_plotly_topology_state"]
                new_ids = {
                    node.id
                    for node in pte.all_nodes(state)
                    if node.id.startswith("agent-")
                    and int(node.id.rsplit("-", 1)[-1]) >= 30
                }
                self.assertEqual(
                    new_ids,
                    {f"agent-{index}" for index in range(30, 40)},
                )
                self.assertEqual(pte.agent_node_count(state), 40)
                self.assertEqual(pte.next_agent_id_preview(state), "agent-40")
                self.assertEqual(len(app.session_state["agent_descriptors"]), 40)
                self.assertEqual(
                    app.session_state["agent_descriptors"]["agent-0"]["profile"],
                    {"fixture_index": 0, "cohort": 1},
                )
                self.assertEqual(
                    app.session_state["agent_descriptors"]["agent-0"][
                        "pathways"
                    ][0]["reasoning"],
                    "path-0",
                )
                self.assertTrue(
                    all(
                        "contract" not in descriptor
                        for descriptor in app.session_state[
                            "agent_descriptors"
                        ].values()
                    )
                )
                self.assertEqual(
                    app.session_state["loaded_project_network_source"][
                        "agent_count"
                    ],
                    30,
                )
                self.assertTrue(
                    all(
                        abs(coordinate) < 10.0
                        for node in pte.all_nodes(state)
                        for coordinate in pte.node_xy(node)
                    )
                )

    def test_network_lock_reports_incomplete_agent_30_before_exposure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            matplotlib_root = temp_root / "matplotlib"
            _make_project(
                project_root,
                1,
                isolated_layers=[
                    {
                        "meta": {
                            "kind": "isolated_layer_network",
                            "layer_key": "fixture-layer",
                            "layer_label": "Fixture Layer",
                        },
                        "network": {
                            "clusters": [],
                            "standalone_nodes": [
                                {
                                    "element_id": f"agent-{index}",
                                    "element_type": "agent",
                                    "agent_type": "fixture",
                                    "label": f"Imported Agent {index}",
                                    "profile": {"fixture_index": index},
                                    "pathways": None,
                                    "x": 400 + index,
                                    "y": 800 + index,
                                }
                                for index in range(30)
                            ],
                            "edges": [],
                        },
                    }
                ],
                publication_agent_count=30,
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(matplotlib_root),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                app.selectbox(key="project_network_selector").select("1").run(
                    timeout=30
                )
                app.button(key="load_project_network_btn").click().run(
                    timeout=30
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Node"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertIn(
                    "agent-30",
                    app.session_state["agent_descriptors"],
                )

                next(
                    button for button in app.button if button.label == "Lock"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertFalse(app.session_state["is_network_locked"])
                self.assertFalse(
                    app.session_state["topology_sequence_diagram_view"]
                )
                lock_error = app.session_state["network_lock_error"]
                self.assertIn("agent-30", lock_error)
                self.assertIn("Agent role", lock_error)
                self.assertIn("Profile variables", lock_error)

                descriptor = dict(
                    app.session_state["agent_descriptors"]["agent-30"]
                )
                descriptor["agent_type"] = "fixture"
                app.session_state["agent_descriptors"]["agent-30"] = descriptor
                topology_state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                topology_state.agent_descriptors["agent-30"] = deepcopy(
                    descriptor
                )
                app = app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Lock"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertFalse(app.session_state["is_network_locked"])
                self.assertFalse(
                    app.session_state["topology_sequence_diagram_view"]
                )
                lock_error = app.session_state["network_lock_error"]
                self.assertIn("agent-30", lock_error)
                self.assertNotIn(
                    "Agent role must be a non-empty identifier",
                    lock_error,
                )
                self.assertIn("Profile variables", lock_error)

                descriptor = dict(
                    app.session_state["agent_descriptors"]["agent-30"]
                )
                descriptor["profile"] = {"fixture_index": 30}
                app.session_state["agent_descriptors"]["agent-30"] = descriptor
                topology_state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                topology_state.agent_descriptors["agent-30"] = deepcopy(
                    descriptor
                )
                app = app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Lock"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertTrue(app.session_state["is_network_locked"])
                self.assertIsNone(app.session_state["network_lock_error"])
                self.assertTrue(
                    app.session_state["topology_sequence_diagram_view"]
                )
                self.assertEqual(
                    app.selectbox(key="topology_sequence_diagram_scope").value,
                    "Auto overview",
                )

                next(
                    button for button in app.button if button.label == "Unlock"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertFalse(app.session_state["is_network_locked"])
                self.assertTrue(
                    app.session_state["topology_sequence_diagram_view"]
                )

                app.toggle(
                    key="topology_sequence_diagram_view"
                ).set_value(False).run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertFalse(
                    app.session_state["topology_sequence_diagram_view"]
                )

    def test_project_dropdown_loads_and_locks_a_published_agent_network(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            project_root = temp_root / "projects"
            matplotlib_root = temp_root / "matplotlib"
            _make_project(
                project_root,
                1,
                standalone_nodes=[
                    {
                        "element_id": "agent-1",
                        "element_type": "agent",
                        "agent_type": "resident",
                        "label": "Resident 1",
                        "profile": {"age": 31, "employment": "employed"},
                        "pathways": [
                            {
                                "kind": "edge",
                                "source_var": "age",
                                "target_var": "employment",
                                "reasoning": "Fixture pathway",
                            }
                        ],
                        "x": 100,
                        "y": 200,
                    }
                ],
            )
            app_path = (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "interface_designs"
                / "interface_v0.0004_1.py"
            )
            with patch.dict(
                os.environ,
                {
                    PROJECT_ROOT_ENV: str(project_root),
                    "MPLCONFIGDIR": str(matplotlib_root),
                },
            ):
                app = AppTest.from_file(
                    str(app_path),
                    default_timeout=30,
                )
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                self.assertEqual(list(app.exception), [])
                selector = app.selectbox(key="project_network_selector")
                self.assertIn("Project 1", selector.options[0])

                selector.select("1").run(timeout=30)
                app.button(key="load_project_network_btn").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(len(app.session_state["layer_"]), 1)
                descriptor = app.session_state["agent_descriptors"]["agent-1"]
                self.assertEqual(descriptor["agent_type"], "resident")
                self.assertEqual(descriptor["profile"]["age"], 31)
                self.assertEqual(
                    descriptor["pathways"][0]["reasoning"],
                    "Fixture pathway",
                )
                imported_layer = app.session_state["layer_"][0]
                imported_state = app.session_state[
                    "interface_plotly_topology_state"
                ]
                self.assertEqual(
                    imported_layer.node_form["agent-1"]["profile"],
                    descriptor["profile"],
                )
                self.assertEqual(
                    imported_state.agent_descriptors["agent-1"],
                    descriptor,
                )
                self.assertEqual(
                    pte.get_layer(imported_state, 1).node_form["agent-1"],
                    descriptor,
                )
                self.assertEqual(
                    app.session_state["loaded_project_network_source"][
                        "publication_fingerprint"
                    ],
                    load_fingerprint(project_root),
                )

                lock_buttons = [
                    button for button in app.button if button.label == "Lock"
                ]
                self.assertEqual(len(lock_buttons), 1)
                lock_buttons[0].click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertTrue(app.session_state["is_network_locked"])
                self.assertTrue(
                    app.selectbox(key="project_network_selector").disabled
                )
                self.assertTrue(
                    app.button(key="load_project_network_btn").disabled
                )
                self.assertGreater(
                    len(app.session_state["signaling_payload_batch"]),
                    0,
                )

                step_0_plan = {
                    "elements": [
                        {
                            "id": "agent-1",
                            "type": "agent",
                            "narrative": descriptor.get("narrative", ""),
                            "element_active": True,
                            "memory_summarize": bool(
                                descriptor.get("memory_summarize", True)
                            ),
                            "memory_token_limit": int(
                                descriptor.get("memory_token_limit", 4096)
                            ),
                            "profile": deepcopy(descriptor["profile"]),
                            "pathways": deepcopy(descriptor["pathways"]),
                            "agent_prompt_design": {
                                "schema_version": (
                                    "simulation_agent_prompt_design.v3"
                                ),
                                "task_planner_instructions": (
                                    "Plan one fixture action."
                                ),
                                "responder_instructions": (
                                    "Respond with one fixture action."
                                ),
                                "authored_task": "Complete the fixture task.",
                                "authored_items": [
                                    {
                                        "item_id": "A1",
                                        "kind": "task",
                                        "text": "Complete the fixture task.",
                                        "authored_subitem_ordinal": 1,
                                        "outcome_contract": {
                                            "mode": "open_response",
                                            "options": [
                                                {
                                                    "key": "OPEN_RESPONSE",
                                                    "label": "Open response",
                                                }
                                            ],
                                        },
                                    }
                                ],
                            },
                            "agent_type": descriptor["agent_type"],
                            "push_inactive_snapshots": True,
                            "abm_snapshot_access": "none",
                        }
                    ],
                    "abm": {
                        "grid_size": 10,
                        "subgrid_size": 5,
                        "cell_capacity": 4,
                        "default_color": "white",
                        "initial_positions": {},
                        "initial_features": [],
                        "dp_colors": {},
                        "access_level": {},
                    },
                    "network": {
                        "signaling_payload_batch": deepcopy(
                            app.session_state["signaling_payload_batch"]
                        ),
                    },
                    "run_config": {
                        "run_id": "project-reader-backend-digestion",
                        "seed": 42,
                        "decision_points": 1,
                        "ticks_per_decision_point": 1,
                        "reflection_ingestion": {"enabled": False},
                    },
                    "lifecycle": {"rules": []},
                }
                processor_obj = simulation_engine_module.processor(
                    step_0_plan=step_0_plan,
                    llm=lambda *_args, **_kwargs: "{}",
                )
                initialization = processor_obj.initialize()
                self.assertTrue(initialization["initialized"])
                self.assertEqual(
                    initialization["materialized_elements"]["agent_ids"],
                    ["agent-1"],
                )
                network_ingestion = initialization[
                    "network_signaling_applied"
                ]
                self.assertGreaterEqual(network_ingestion["payloads"], 1)
                self.assertTrue(
                    all(
                        result["ok"]
                        for result in network_ingestion["results"]
                    )
                )

    def test_uploaders_are_removed_and_artifact_catalog_remains(self) -> None:
        source_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        source = source_path.read_text(encoding="utf-8")
        self.assertNotIn("network_json_uploader", source)
        self.assertNotIn('"Upload Network JSON"', source)
        self.assertNotIn("artifact_json_uploader", source)
        self.assertNotIn('"Apply Artifact"', source)
        self.assertIn('"Active project"', source)
        self.assertIn('"Saved artifacts"', source)
        self.assertIn('"Load artifact"', source)
        self.assertIn('"Import Network"', source)


def load_fingerprint(project_root: Path) -> str:
    import json

    publication_path = (
        project_root
        / "project_1"
        / "network_builder_1"
        / "publication.json"
    )
    return str(
        json.loads(publication_path.read_text(encoding="utf-8"))[
            "publication_fingerprint"
        ]
    )


if __name__ == "__main__":
    unittest.main()
