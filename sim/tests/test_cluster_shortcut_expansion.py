from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.runtime import (
    simulation_engine_v1_active_dev as simulation_engine_module,
)
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV


class ClusterShortcutExpansionTests(unittest.TestCase):
    @staticmethod
    def _app_path() -> Path:
        return (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )

    @staticmethod
    def _button(app: AppTest, label: str):
        return next(button for button in app.button if button.label == label)

    @staticmethod
    def _add_directed_edge(app: AppTest, source_id: str, target_id: str) -> AppTest:
        app.multiselect(
            key="interface_plotly_topology_edge_sources"
        ).set_value([source_id])
        app.multiselect(
            key="interface_plotly_topology_edge_targets"
        ).set_value([target_id])
        app.run(timeout=30)
        next(
            button
            for button in app.button
            if button.label == "Add Directed Edges"
        ).click().run(timeout=30)
        return app

    @staticmethod
    def _payload_edge_pairs(app: AppTest) -> set[tuple[str, str]]:
        return {
            (
                str(payload["element_id"]),
                str(connection["element_id"]),
            )
            for payload in app.session_state["signaling_payload_batch"]
            for connection in payload.get("element_connections", [])
        }

    @staticmethod
    def _complete_agent_grounding(app: AppTest) -> None:
        descriptor_stores = [
            app.session_state["agent_descriptors"],
            app.session_state[
                "interface_plotly_topology_state"
            ].agent_descriptors,
        ]
        for store in descriptor_stores:
            for agent_id, descriptor in list(store.items()):
                store[agent_id] = {
                    **dict(descriptor),
                    "agent_type": "fixture",
                    "profile": {"fixture_id": agent_id},
                }

    @staticmethod
    def _runtime_edge_pairs(app: AppTest) -> set[tuple[str, str]]:
        network_obj = simulation_engine_module.network()
        for payload in app.session_state["signaling_payload_batch"]:
            network_obj.network_object_landing(payload)
        return {
            (str(source_id), str(target_id))
            for graph_obj in network_obj.layer_index.values()
            for source_id, target_id in graph_obj.edges()
        }

    def _fresh_app(self, temp_root: Path) -> AppTest:
        environment = {
            PROJECT_ROOT_ENV: str(temp_root / "projects"),
            "MPLCONFIGDIR": str(temp_root / "matplotlib"),
        }
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        return AppTest.from_file(
            str(self._app_path()),
            default_timeout=30,
        ).run(timeout=30)

    def test_same_layer_shortcuts_compile_to_exact_concrete_network(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = self._fresh_app(Path(temp_dir))
            self._button(app, "Add Layer").click().run(timeout=30)

            app.number_input(
                key="interface_plotly_topology_cluster_agent_count"
            ).set_value(2).run(timeout=30)
            self._button(app, "Add Agent Cluster").click().run(timeout=30)
            app.number_input(
                key="interface_plotly_topology_cluster_agent_count"
            ).set_value(3).run(timeout=30)
            self._button(app, "Add Agent Cluster").click().run(timeout=30)
            self._button(app, "Add Agent Node").click().run(timeout=30)
            self._button(app, "Add Generator Node").click().run(timeout=30)

            state = app.session_state["interface_plotly_topology_state"]
            layer = state.layer_[0]
            clusters = sorted(
                (
                    node
                    for node in layer.nodes
                    if pte.node_kind(node) == pte.NODE_CLUSTER
                ),
                key=lambda node: node.id,
            )
            source_cluster, target_cluster = clusters
            source_children = sorted(
                layer.cluster_membership[source_cluster.id]
            )
            target_children = sorted(
                layer.cluster_membership[target_cluster.id]
            )
            external_agent = next(
                node.id
                for node in layer.nodes
                if pte.node_kind(node) == pte.NODE_AGENT
                and node.id not in set(source_children) | set(target_children)
            )
            generator = next(
                node.id
                for node in layer.nodes
                if pte.node_kind(node) == pte.NODE_GENERATOR
            )

            self._add_directed_edge(
                app,
                source_cluster.id,
                target_cluster.id,
            )
            self._add_directed_edge(app, source_cluster.id, external_agent)
            self._add_directed_edge(app, source_cluster.id, generator)
            self._add_directed_edge(app, generator, target_cluster.id)

            legacy_layer = app.session_state["layer_"][0]
            self.assertEqual(
                legacy_layer.cluster_membership[source_cluster.id],
                set(source_children),
            )
            self.assertNotIn(
                external_agent,
                legacy_layer.cluster_membership[source_cluster.id],
            )
            shortcut_edge = next(
                edge
                for edge in legacy_layer.edges
                if edge.source == source_cluster.id
                and edge.target == external_agent
            )
            self.assertEqual(
                shortcut_edge.asdict()["data"]["edge_kind"],
                pte.EDGE_WITHIN_LAYER,
            )

            self._complete_agent_grounding(app)
            self._button(app, "Lock").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])

            expected_pairs = {
                (source_child, target_child)
                for source_child in source_children
                for target_child in target_children
            }
            expected_pairs.update(
                (source_child, external_agent)
                for source_child in source_children
            )
            expected_pairs.update(
                (source_child, generator)
                for source_child in source_children
            )
            expected_pairs.update(
                (generator, target_child)
                for target_child in target_children
            )

            self.assertEqual(self._payload_edge_pairs(app), expected_pairs)
            self.assertEqual(self._runtime_edge_pairs(app), expected_pairs)
            self.assertTrue(
                all(
                    not source_id.startswith("cluster-")
                    and not target_id.startswith("cluster-")
                    for source_id, target_id in expected_pairs
                )
            )
            self.assertTrue(
                expected_pairs.isdisjoint(
                    {
                        (target_id, source_id)
                        for source_id, target_id in expected_pairs
                    }
                )
            )

            self._button(app, "Unlock").click().run(timeout=30)
            removed_target_child = target_children[0]
            legacy_layer.edges = [
                edge
                for edge in legacy_layer.edges
                if not (
                    (
                        edge.source == source_cluster.id
                        and edge.target == external_agent
                    )
                    or edge.source == removed_target_child
                    or edge.target == removed_target_child
                )
            ]
            legacy_layer.nodes = [
                node
                for node in legacy_layer.nodes
                if node.id != removed_target_child
            ]
            legacy_layer.cluster_membership[target_cluster.id].discard(
                removed_target_child
            )
            legacy_layer.node_form.pop(removed_target_child, None)
            app.session_state["agent_descriptors"].pop(
                removed_target_child,
                None,
            )

            self._button(app, "Lock").click().run(timeout=30)
            updated_state = app.session_state["interface_plotly_topology_state"]
            updated_layer = updated_state.layer_[0]
            remaining_target_children = sorted(
                updated_layer.cluster_membership[target_cluster.id]
            )
            self.assertEqual(
                remaining_target_children,
                target_children[1:],
            )
            self.assertIn(
                external_agent,
                {node.id for node in updated_layer.nodes},
            )

            rebuilt_pairs = {
                (source_child, target_child)
                for source_child in source_children
                for target_child in remaining_target_children
            }
            rebuilt_pairs.update(
                (source_child, generator)
                for source_child in source_children
            )
            rebuilt_pairs.update(
                (generator, target_child)
                for target_child in remaining_target_children
            )
            self.assertEqual(self._payload_edge_pairs(app), rebuilt_pairs)
            self.assertEqual(self._runtime_edge_pairs(app), rebuilt_pairs)

    def test_cross_layer_cluster_shortcut_compiles_cartesian_product(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = self._fresh_app(Path(temp_dir))
            self._button(app, "Add Layer").click().run(timeout=30)
            app.number_input(
                key="interface_plotly_topology_cluster_agent_count"
            ).set_value(2).run(timeout=30)
            self._button(app, "Add Agent Cluster").click().run(timeout=30)

            self._button(app, "Add Layer").click().run(timeout=30)
            app.selectbox(
                key="interface_plotly_topology_add_layer_target"
            ).select(2).run(timeout=30)
            app.number_input(
                key="interface_plotly_topology_cluster_agent_count"
            ).set_value(3).run(timeout=30)
            self._button(app, "Add Agent Cluster").click().run(timeout=30)

            state = app.session_state["interface_plotly_topology_state"]
            source_cluster = next(
                node
                for node in pte.get_layer(state, 1).nodes
                if pte.node_kind(node) == pte.NODE_CLUSTER
            )
            target_cluster = next(
                node
                for node in pte.get_layer(state, 2).nodes
                if pte.node_kind(node) == pte.NODE_CLUSTER
            )
            source_children = sorted(
                pte.get_layer(state, 1).cluster_membership[source_cluster.id]
            )
            target_children = sorted(
                pte.get_layer(state, 2).cluster_membership[target_cluster.id]
            )

            self._add_directed_edge(
                app,
                source_cluster.id,
                target_cluster.id,
            )
            self._complete_agent_grounding(app)
            self._button(app, "Lock").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])

            expected_pairs = {
                (source_child, target_child)
                for source_child in source_children
                for target_child in target_children
            }
            self.assertEqual(len(expected_pairs), 6)
            self.assertEqual(self._payload_edge_pairs(app), expected_pairs)
            self.assertEqual(self._runtime_edge_pairs(app), expected_pairs)


if __name__ == "__main__":
    unittest.main()
