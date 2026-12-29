from __future__ import annotations

import math
import unittest
from copy import deepcopy
from dataclasses import asdict

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs.isolated_layer_layout_helpers import (
    build_isolated_import_layout,
)


def _imported_agent(agent_id: str, layer_id: int) -> pte.StreamlitFlowNode:
    return pte.make_node(
        node_id=agent_id,
        kind=pte.NODE_AGENT,
        layer_id=layer_id,
        label=f"Imported {agent_id}",
        x=0.0,
        y=0.0,
    )


class ImportedAgentAllocationTests(unittest.TestCase):
    def test_fresh_sessions_keep_padded_agent_ids_and_global_labels(self) -> None:
        state = pte.build_empty_topology_state()

        self.assertEqual(pte.next_agent_id_preview(state), "agent-001")
        cluster = pte.add_cluster(state, agent_count=3)
        children = sorted(
            pte.child_agents_for_cluster(state, cluster.id),
            key=lambda node: int(node.id.rsplit("-", 1)[-1]),
        )

        self.assertEqual(
            [node.id for node in children],
            ["agent-001", "agent-002", "agent-003"],
        )
        self.assertEqual(
            [pte.node_label(node) for node in children],
            ["Agent 001", "Agent 002", "Agent 003"],
        )
        self.assertEqual(pte.next_agent_id_preview(state), "agent-004")

    def test_project_ids_continue_globally_across_layers_and_clusters(self) -> None:
        layers = [
            pte.layer_container(
                layer_id=1,
                layer_kind="isolated_import",
                layer_key="citizens",
            ),
            pte.layer_container(
                layer_id=2,
                layer_kind="isolated_import",
                layer_key="institutions",
            ),
        ]
        state = pte.TopologyEditorState(
            layer_=layers,
            active_layer_id=1,
            visible_layer_ids={1, 2},
        )
        imported_profiles: dict[str, dict[str, object]] = {}
        for index in range(30):
            layer = layers[0] if index < 15 else layers[1]
            agent_id = f"agent-{index}"
            layer.nodes.append(_imported_agent(agent_id, layer.layer_id))
            descriptor = {
                **pte.default_agent_settings(agent_id),
                "profile": {"fixture_index": index},
                "pathways": [{"kind": "edge", "reasoning": f"path-{index}"}],
                "agent_type": "fixture",
            }
            state.agent_descriptors[agent_id] = descriptor
            imported_profiles[agent_id] = deepcopy(descriptor)

        synthetic = pte.layer_container(
            layer_id=3,
            layer_kind="cross_layer_synthetic",
        )
        synthetic.nodes.append(_imported_agent("agent-999", synthetic.layer_id))
        state.layer_.append(synthetic)
        pte.normalize_topology_editor_state(state)

        self.assertEqual(pte.agent_node_count(state), 30)
        self.assertEqual(state.next_agent_id, 30)
        self.assertEqual(pte.next_agent_id_preview(state), "agent-30")

        first_cluster = pte.add_cluster(state, layer_id=1, agent_count=5)
        second_cluster = pte.add_cluster(state, layer_id=2, agent_count=5)
        new_children = sorted(
            [
                *pte.child_agents_for_cluster(state, first_cluster.id),
                *pte.child_agents_for_cluster(state, second_cluster.id),
            ],
            key=lambda node: int(node.id.rsplit("-", 1)[-1]),
        )

        self.assertEqual(
            [node.id for node in new_children],
            [f"agent-{index}" for index in range(30, 40)],
        )
        self.assertEqual(
            [pte.node_label(node) for node in new_children],
            [f"Agent {index}" for index in range(30, 40)],
        )
        self.assertEqual(pte.agent_node_count(state), 40)
        self.assertEqual(pte.next_agent_id_preview(state), "agent-40")
        self.assertTrue(
            {f"agent-{index}" for index in range(40)}.issubset(
                set(state.agent_descriptors)
            )
        )
        for agent_id, descriptor in imported_profiles.items():
            self.assertEqual(state.agent_descriptors[agent_id], descriptor)

        for layer in state.layer_:
            if layer.layer_kind == "cross_layer_synthetic":
                continue
            layer.nodes = [
                node
                for node in layer.nodes
                if pte.node_kind(node) != pte.NODE_AGENT
            ]
        pte.normalize_topology_editor_state(state)
        self.assertEqual(pte.agent_node_count(state), 0)
        self.assertEqual(pte.next_agent_id_preview(state), "agent-40")


class ImportedClusterGeometryTests(unittest.TestCase):
    def test_small_imported_and_toolbox_clusters_keep_circle_geometry(self) -> None:
        standalone_nodes = [
            {
                "element_id": f"agent-{index}",
                "element_type": "agent",
                "label": f"Agent {index}",
                "x": 400.0 + index,
                "y": 800.0 + index,
            }
            for index in range(15)
        ]
        layout = build_isolated_import_layout(standalone_nodes)

        self.assertEqual(layout["layout_mode"], "default_cluster_circular")
        self.assertEqual(layout["coordinate_system"], "plotly")
        self.assertEqual(layout["cluster_radius"], pte.DEFAULT_CLUSTER_RADIUS)
        hub_x, hub_y = layout["hub_position"]
        self.assertEqual((hub_x, hub_y), (0.0, 0.0))
        for spec in layout["node_specs"]:
            distance = math.hypot(spec["x"] - hub_x, spec["y"] - hub_y)
            self.assertAlmostEqual(
                distance,
                pte.DEFAULT_CLUSTER_RADIUS,
                places=9,
            )
            self.assertLess(abs(spec["x"]), 10.0)
            self.assertLess(abs(spec["y"]), 10.0)

        state = pte.build_empty_topology_state()
        imported_hub = pte.make_node(
            node_id="cluster-import__fixture",
            kind=pte.NODE_CLUSTER,
            layer_id=1,
            label="Imported Cluster",
            x=hub_x,
            y=hub_y,
        )
        state.layer_[0].nodes.append(imported_hub)
        state.layer_[0].cluster_membership[imported_hub.id] = set()
        for spec in layout["node_specs"]:
            child = pte.make_node(
                node_id=spec["element_id"],
                kind=pte.NODE_AGENT,
                layer_id=1,
                label=spec["label"],
                x=spec["x"],
                y=spec["y"],
            )
            child.data["cluster_parent_id"] = imported_hub.id
            state.layer_[0].nodes.append(child)
            state.layer_[0].cluster_membership[imported_hub.id].add(child.id)
            state.layer_[0].edges.append(
                pte.make_edge(
                    imported_hub.id,
                    child.id,
                    pte.EDGE_CLUSTER_MEMBERSHIP,
                )
            )
        pte.normalize_topology_editor_state(state)

        toolbox_cluster = pte.add_cluster(state, agent_count=5)
        toolbox_x, toolbox_y = pte.node_xy(toolbox_cluster)
        self.assertGreaterEqual(
            math.hypot(toolbox_x - hub_x, toolbox_y - hub_y),
            (2 * pte.DEFAULT_CLUSTER_RADIUS) + pte.CLUSTER_FOOTPRINT_MARGIN,
        )
        self.assertLess(math.hypot(toolbox_x - hub_x, toolbox_y - hub_y), 5.0)
        for child in pte.child_agents_for_cluster(state, toolbox_cluster.id):
            child_x, child_y = pte.node_xy(child)
            self.assertAlmostEqual(
                math.hypot(child_x - toolbox_x, child_y - toolbox_y),
                pte.DEFAULT_CLUSTER_RADIUS,
                places=9,
            )

    def test_clockwise_placement_uses_the_occupied_rectangle(self) -> None:
        layer = pte.layer_container(layer_id=1)
        positions: list[tuple[float, float]] = []
        for index in range(5):
            position = pte.next_node_position(layer)
            positions.append(position)
            layer.nodes.append(
                pte.make_node(
                    node_id=f"agent-{index:03d}",
                    kind=pte.NODE_AGENT,
                    layer_id=1,
                    label=f"Agent {index}",
                    x=position[0],
                    y=position[1],
                )
            )

        step = (
            (2.0 * pte.STANDALONE_FOOTPRINT_RADIUS)
            + pte.CLUSTER_FOOTPRINT_MARGIN
        )
        self.assertEqual(positions[0], (0.0, 0.0))
        self.assertEqual(positions[1], (step, 0.0))
        self.assertEqual(positions[2], (step / 2.0, -step))
        self.assertEqual(positions[3], (-step, -step / 2.0))
        self.assertEqual(positions[4], (0.0, step))

        footprints = pte._layer_layout_footprints(layer)
        for index, source in enumerate(footprints):
            for target in footprints[index + 1 :]:
                self.assertGreaterEqual(
                    math.hypot(
                        source.center_x - target.center_x,
                        source.center_y - target.center_y,
                    )
                    + 1e-9,
                    source.radius
                    + target.radius
                    + pte.CLUSTER_FOOTPRINT_MARGIN,
                )

    def test_scene_is_minimum_five_by_five_and_grows_as_a_square(self) -> None:
        state = pte.build_empty_topology_state()
        empty_bounds = pte._scene_bounds(state)
        self.assertEqual(empty_bounds[:4], (-2.5, 2.5, -2.5, 2.5))

        pte.add_node(
            state,
            kind=pte.NODE_AGENT,
            layer_id=1,
            x=7.0,
            y=-2.0,
        )
        pte.add_node(
            state,
            kind=pte.NODE_GENERATOR,
            layer_id=1,
            x=0.0,
            y=0.0,
        )
        bounds = pte._scene_bounds(state)
        x_span = bounds[1] - bounds[0]
        y_span = bounds[3] - bounds[2]
        self.assertGreater(x_span, pte.DEFAULT_PLANE_SIZE)
        self.assertAlmostEqual(x_span, y_span, places=9)

        occupied = pte._footprint_bounds(
            pte._layer_layout_footprints(state.layer_[0])
        )
        self.assertGreaterEqual(
            occupied[0] - bounds[0] + 1e-9,
            pte.CLUSTER_FOOTPRINT_MARGIN,
        )
        self.assertGreaterEqual(
            bounds[1] - occupied[1] + 1e-9,
            pte.CLUSTER_FOOTPRINT_MARGIN,
        )
        self.assertGreaterEqual(
            occupied[2] - bounds[2] + 1e-9,
            pte.CLUSTER_FOOTPRINT_MARGIN,
        )
        self.assertGreaterEqual(
            bounds[3] - occupied[3] + 1e-9,
            pte.CLUSTER_FOOTPRINT_MARGIN,
        )

    def test_collapsing_a_cluster_does_not_change_square_bounds(self) -> None:
        state = pte.build_empty_topology_state()
        cluster = pte.add_cluster(state, agent_count=30)
        expanded_bounds = pte._scene_bounds(state)
        state.collapsed_by_layer[1] = {cluster.id}
        collapsed_bounds = pte._scene_bounds(state)

        self.assertEqual(collapsed_bounds, expanded_bounds)
        self.assertAlmostEqual(
            collapsed_bounds[1] - collapsed_bounds[0],
            collapsed_bounds[3] - collapsed_bounds[2],
            places=9,
        )

    def test_mixed_radii_rotate_and_survive_hydration(self) -> None:
        state = pte.build_empty_topology_state()
        agent = pte.add_node(state, kind=pte.NODE_AGENT)
        cluster = pte.add_cluster(state, agent_count=5, radius=2.0)
        generator = pte.add_node(state, kind=pte.NODE_GENERATOR)

        agent_x, agent_y = pte.node_xy(agent)
        cluster_x, cluster_y = pte.node_xy(cluster)
        generator_x, generator_y = pte.node_xy(generator)
        self.assertEqual((agent_x, agent_y), (0.0, 0.0))
        self.assertGreater(cluster_x, agent_x)
        self.assertEqual(cluster_y, agent_y)
        self.assertLess(generator_y, min(agent_y, cluster_y))
        self.assertGreater(generator_x, agent_x)
        self.assertLess(generator_x, cluster_x)

        next_before = pte.next_node_position(state.layer_[0])
        hydrated = pte.hydrate_topology_editor_state(asdict(state))
        self.assertIsNotNone(hydrated)
        assert hydrated is not None
        self.assertEqual(
            {
                node.id: pte.node_xy(node)
                for node in pte.all_nodes(hydrated)
            },
            {
                node.id: pte.node_xy(node)
                for node in pte.all_nodes(state)
            },
        )
        self.assertEqual(
            pte.next_node_position(hydrated.layer_[0]),
            next_before,
        )

    def test_adaptive_cluster_rings_are_deterministic_and_spaced(self) -> None:
        small = pte.adaptive_cluster_layout(1.0, -2.0, 15)
        self.assertEqual(
            list(small.positions),
            pte.circular_cluster_positions(1.0, -2.0, 15),
        )
        self.assertEqual(small.ring_radii, (pte.DEFAULT_CLUSTER_RADIUS,))

        for agent_count in (30, 100, 405):
            first = pte.adaptive_cluster_layout(0.0, 0.0, agent_count)
            second = pte.adaptive_cluster_layout(0.0, 0.0, agent_count)
            self.assertEqual(first, second)
            self.assertEqual(len(first.positions), agent_count)
            self.assertGreater(len(first.ring_radii), 1)
            minimum_distance = min(
                math.dist(source, target)
                for index, source in enumerate(first.positions)
                for target in first.positions[index + 1 :]
            )
            self.assertGreaterEqual(
                minimum_distance + 1e-9,
                pte.MIN_CLUSTER_MEMBER_SPACING,
            )

    def test_large_import_then_add_cluster_keeps_scene_bounded(self) -> None:
        standalone_nodes = [
            {
                "element_id": f"agent-{index:03d}",
                "element_type": "agent",
                "label": f"Agent {index}",
                "x": 1000.0 + index,
                "y": 2000.0 + index,
            }
            for index in range(405)
        ]
        layout = build_isolated_import_layout(standalone_nodes)
        self.assertEqual(layout["layout_mode"], "adaptive_cluster_rings")
        self.assertGreater(len(layout["cluster_ring_radii"]), 1)

        state = pte.build_empty_topology_state()
        layer = state.layer_[0]
        hub_x, hub_y = layout["hub_position"]
        hub = pte.make_node(
            node_id="cluster-import__large",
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
                pte.make_edge(hub.id, child.id, pte.EDGE_CLUSTER_MEMBERSHIP)
            )
        pte.normalize_topology_editor_state(state)
        edge_count_before = len(pte.all_edges(state))

        added = pte.add_cluster(state, agent_count=5)
        added_x, added_y = pte.node_xy(added)
        distance = math.hypot(added_x - hub_x, added_y - hub_y)
        self.assertGreater(added_x, hub_x)
        self.assertAlmostEqual(added_y, hub_y, places=9)
        self.assertLess(distance, 20.0)
        self.assertGreater(
            distance,
            float(layout["cluster_radius"]) + pte.DEFAULT_CLUSTER_RADIUS,
        )
        bounds = pte._scene_bounds(state)
        self.assertLess(bounds[1] - bounds[0], 25.0)
        self.assertLess(bounds[3] - bounds[2], 25.0)
        self.assertAlmostEqual(
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            places=9,
        )
        self.assertEqual(
            len(pte.all_edges(state)),
            edge_count_before + 5,
        )

        figure = pte.build_topology_figure(state)
        agent_trace = next(
            trace for trace in figure.data if trace.name == "Agent nodes"
        )
        self.assertLessEqual(sum(bool(label) for label in agent_trace.text), 1)
        self.assertTrue(all(agent_trace.hovertext))
        aspect = figure.layout.scene.aspectratio
        x_span = bounds[1] - bounds[0]
        y_span = bounds[3] - bounds[2]
        self.assertAlmostEqual(float(aspect.x), float(aspect.y), places=9)
        self.assertAlmostEqual(x_span, y_span, places=9)


if __name__ == "__main__":
    unittest.main()
