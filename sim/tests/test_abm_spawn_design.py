from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from tests.fragment_app_test import FragmentAppTest as AppTest

from tests.llm_lock_steps import lock_llm_configuration
from simulation_engine.interface_designs.abm_grid_design_section import (
    build_locked_abm_payload,
)
from simulation_engine.runtime import (
    simulation_engine_v1_active_dev as simulation_engine_module,
)
from simulation_engine.interface_designs.abm_spawn_design import (
    CIRCLE_ANCHORS,
    LINE_PRESETS,
    PATTERN_CIRCULAR,
    PATTERN_LINEAR,
    PATTERN_UNIFORM,
    SpawnDesignError,
    build_shape_cells,
    collect_spawn_layers,
    draw_agent_position_overlay,
    ensure_spawn_design_state,
    export_spawn_design_state,
    generate_initial_positions,
    render_spawn_preview,
    restore_spawn_design_state,
)


@dataclass
class DummyNode:
    id: str


@dataclass
class DummyLayer:
    layer_id: int
    nodes: list[DummyNode] = field(default_factory=list)
    layer_kind: str = "manual"
    layer_key: str = ""
    layer_label: str = ""


def _descriptors(agent_ids: list[str], agent_type: str = "citizen") -> dict:
    return {
        agent_id: {
            "id": agent_id,
            "agent_type": agent_type,
            "element_active": True,
        }
        for agent_id in agent_ids
    }


class SpawnLayerDiscoveryTests(unittest.TestCase):
    def test_collects_source_layers_and_ignores_synthetic_copies(self) -> None:
        descriptors = {
            **_descriptors(["agent-0", "agent-1"], "citizen"),
            **_descriptors(["agent-2"], "responder"),
        }
        layers = [
            DummyLayer(
                2,
                [DummyNode("agent-2")],
                layer_kind="isolated_import",
                layer_key="responder",
                layer_label="Layer responder",
            ),
            DummyLayer(
                99,
                [DummyNode("agent-0"), DummyNode("agent-2")],
                layer_kind="cross_layer_synthetic",
            ),
            DummyLayer(
                1,
                [DummyNode("cluster-1"), DummyNode("agent-0"), DummyNode("agent-1")],
                layer_kind="isolated_import",
                layer_key="citizen",
                layer_label="Layer citizen",
            ),
        ]

        specs = collect_spawn_layers(layers, descriptors)

        self.assertEqual([spec.layer_id for spec in specs], [1, 2])
        self.assertEqual(specs[0].agent_ids, ("agent-0", "agent-1"))
        self.assertEqual(specs[0].agent_types, ("citizen",))
        self.assertEqual(specs[1].agent_ids, ("agent-2",))

    def test_rejects_duplicate_and_unmapped_agents(self) -> None:
        descriptors = _descriptors(["agent-0", "agent-1"])

        with self.assertRaisesRegex(SpawnDesignError, "both layer 1 and layer 2"):
            collect_spawn_layers(
                [
                    DummyLayer(1, [DummyNode("agent-0")]),
                    DummyLayer(2, [DummyNode("agent-0"), DummyNode("agent-1")]),
                ],
                descriptors,
            )

        with self.assertRaisesRegex(SpawnDesignError, "not assigned"):
            collect_spawn_layers(
                [DummyLayer(1, [DummyNode("agent-0")])],
                descriptors,
            )


class SpawnGenerationTests(unittest.TestCase):
    def _single_layer_specs(self, count: int):
        agent_ids = [f"agent-{index}" for index in range(count)]
        descriptors = _descriptors(agent_ids)
        specs = collect_spawn_layers(
            [DummyLayer(1, [DummyNode(agent_id) for agent_id in agent_ids])],
            descriptors,
        )
        return agent_ids, specs

    def test_generation_is_deterministic_complete_and_capacity_safe(self) -> None:
        agent_ids = [f"agent-{index}" for index in range(60)]
        descriptors = {
            **_descriptors(agent_ids[:30], "citizen"),
            **_descriptors(agent_ids[30:], "responder"),
        }
        specs = collect_spawn_layers(
            [
                DummyLayer(1, [DummyNode(agent_id) for agent_id in agent_ids[:30]]),
                DummyLayer(2, [DummyNode(agent_id) for agent_id in agent_ids[30:]]),
            ],
            descriptors,
        )
        configs = {
            "1": {
                "pattern": PATTERN_LINEAR,
                "line_preset": "north_edge",
                "strength": 0.70,
            },
            "2": {
                "pattern": PATTERN_CIRCULAR,
                "circle_anchor": "south_east",
                "radius_cells": 2,
                "strength": 0.85,
            },
        }

        first = generate_initial_positions(
            specs,
            configs,
            grid_size=10,
            subgrid_size=2,
            cell_capacity=15,
            seed=42,
        )
        second = generate_initial_positions(
            specs,
            configs,
            grid_size=10,
            subgrid_size=2,
            cell_capacity=15,
            seed=42,
        )
        changed_seed = generate_initial_positions(
            specs,
            configs,
            grid_size=10,
            subgrid_size=2,
            cell_capacity=15,
            seed=43,
        )

        self.assertEqual(first.positions, second.positions)
        self.assertNotEqual(first.positions, changed_seed.positions)
        self.assertEqual(set(first.positions), set(agent_ids))
        self.assertEqual(
            first.positions_by_layer[1],
            {
                agent_id: first.positions[agent_id]
                for agent_id in agent_ids[:30]
            },
        )
        self.assertTrue(
            all(
                0 <= coordinate < 10
                for position in first.positions.values()
                for coordinate in position
            )
        )
        self.assertGreaterEqual(first.required_cell_capacity, 15)
        self.assertEqual(
            first.required_cell_capacity,
            max(15, max(len(occupants) for occupants in first.occupancy.values())),
        )
        payload = build_locked_abm_payload(
            design_mode="manual",
            grid_size=10,
            subgrid_size=2,
            total_agents=len(agent_ids),
            dp_colors={1: {0: "white"}},
            initial_positions=first.positions,
            cell_capacity=first.required_cell_capacity,
        )
        self.assertEqual(payload["initial_positions"], first.positions)
        self.assertEqual(
            payload["cell_capacity"], first.required_cell_capacity
        )

    def test_all_linear_presets_are_literal_at_full_probability(self) -> None:
        _agent_ids, specs = self._single_layer_specs(81)
        for preset in LINE_PRESETS:
            with self.subTest(preset=preset):
                config = {
                    "pattern": PATTERN_LINEAR,
                    "line_preset": preset,
                    "strength": 1.0,
                }
                result = generate_initial_positions(
                    specs,
                    {"1": config},
                    grid_size=9,
                    subgrid_size=3,
                    cell_capacity=1,
                    seed=42,
                )
                shape_cells = set(build_shape_cells(config, grid_size=9))
                self.assertTrue(shape_cells)
                self.assertTrue(
                    all(tuple(position) in shape_cells for position in result.positions.values())
                )

    def test_circular_ring_is_literal_at_full_probability(self) -> None:
        _agent_ids, specs = self._single_layer_specs(120)
        for anchor in CIRCLE_ANCHORS:
            with self.subTest(anchor=anchor):
                config = {
                    "pattern": PATTERN_CIRCULAR,
                    "circle_anchor": anchor,
                    "radius_cells": 3,
                    "strength": 1.0,
                }
                result = generate_initial_positions(
                    specs,
                    {"1": config},
                    grid_size=12,
                    subgrid_size=3,
                    cell_capacity=1,
                    seed=42,
                )
                shape_cells = set(build_shape_cells(config, grid_size=12))
                self.assertTrue(
                    all(tuple(position) in shape_cells for position in result.positions.values())
                )
                self.assertTrue(
                    all(0 <= coordinate < 12 for cell in shape_cells for coordinate in cell)
                )

    def test_zero_probability_matches_uniform_for_same_seed(self) -> None:
        _agent_ids, specs = self._single_layer_specs(200)
        uniform = generate_initial_positions(
            specs,
            {"1": {"pattern": PATTERN_UNIFORM}},
            grid_size=20,
            subgrid_size=2,
            cell_capacity=1,
            seed=42,
        )
        linear_zero = generate_initial_positions(
            specs,
            {
                "1": {
                    "pattern": PATTERN_LINEAR,
                    "line_preset": "north_edge",
                    "strength": 0.0,
                }
            },
            grid_size=20,
            subgrid_size=2,
            cell_capacity=1,
            seed=42,
        )
        circular_zero = generate_initial_positions(
            specs,
            {
                "1": {
                    "pattern": PATTERN_CIRCULAR,
                    "circle_anchor": "north",
                    "radius_cells": 5,
                    "strength": 0.0,
                }
            },
            grid_size=20,
            subgrid_size=2,
            cell_capacity=1,
            seed=42,
        )
        self.assertEqual(linear_zero.positions, uniform.positions)
        self.assertEqual(circular_zero.positions, uniform.positions)
        self.assertEqual(linear_zero.shape_agent_ids_by_layer[1], ())
        self.assertEqual(circular_zero.shape_agent_ids_by_layer[1], ())

    def test_intermediate_probability_uses_exact_half_up_quota(self) -> None:
        agent_ids, specs = self._single_layer_specs(15)
        result = generate_initial_positions(
            specs,
            {
                "1": {
                    "pattern": PATTERN_LINEAR,
                    "line_preset": "center_horizontal",
                    "strength": 0.70,
                }
            },
            grid_size=8,
            subgrid_size=2,
            cell_capacity=1,
            seed=42,
        )
        self.assertEqual(len(result.shape_agent_ids_by_layer[1]), 11)
        self.assertEqual(
            set(result.shape_agent_ids_by_layer[1]).issubset(set(agent_ids)),
            True,
        )

    def test_capacity_elevates_instead_of_weakening_strict_shape(self) -> None:
        _agent_ids, specs = self._single_layer_specs(25)
        result = generate_initial_positions(
            specs,
            {
                "1": {
                    "pattern": PATTERN_LINEAR,
                    "line_preset": "north_edge",
                    "strength": 1.0,
                }
            },
            grid_size=1,
            subgrid_size=1,
            cell_capacity=1,
            seed=42,
        )
        self.assertEqual(set(map(tuple, result.positions.values())), {(0, 0)})
        self.assertEqual(result.required_cell_capacity, 25)

    def test_preview_selected_layer_is_subset_of_show_all(self) -> None:
        descriptors = {
            **_descriptors(["agent-0", "agent-1"], "citizen"),
            **_descriptors(["agent-2", "agent-3"], "responder"),
        }
        specs = collect_spawn_layers(
            [
                DummyLayer(1, [DummyNode("agent-0"), DummyNode("agent-1")]),
                DummyLayer(2, [DummyNode("agent-2"), DummyNode("agent-3")]),
            ],
            descriptors,
        )
        generation = generate_initial_positions(
            specs,
            {
                "1": {"pattern": PATTERN_UNIFORM},
                "2": {
                    "pattern": PATTERN_CIRCULAR,
                    "circle_anchor": "center",
                    "radius_cells": 2,
                    "strength": 0.7,
                },
            },
            grid_size=8,
            subgrid_size=2,
            cell_capacity=1,
            seed=42,
        )

        selected_figure = render_spawn_preview(
            generation=generation,
            layer_specs=specs,
            grid_size=8,
            subgrid_size=2,
            visible_layer_ids=[2],
            title="Layer 2",
        )
        all_figure = render_spawn_preview(
            generation=generation,
            layer_specs=specs,
            grid_size=8,
            subgrid_size=2,
            visible_layer_ids=[1, 2],
            title="All",
        )
        try:
            self.assertEqual(
                len(selected_figure.axes[0].collections[0].get_offsets()),
                len(generation.positions_by_layer[2]),
            )
            all_point_count = sum(
                len(collection.get_offsets())
                for collection in all_figure.axes[0].collections
            )
            self.assertEqual(all_point_count, len(generation.positions))
        finally:
            plt.close(selected_figure)
            plt.close(all_figure)

    def test_reusable_overlay_draws_every_layer_and_offsets_shared_cells(self) -> None:
        descriptors = {
            **_descriptors(["agent-0", "agent-1"], "citizen"),
            **_descriptors(["agent-2", "agent-3"], "responder"),
        }
        specs = collect_spawn_layers(
            [
                DummyLayer(1, [DummyNode("agent-0"), DummyNode("agent-1")]),
                DummyLayer(2, [DummyNode("agent-2"), DummyNode("agent-3")]),
            ],
            descriptors,
        )
        positions_by_layer = {
            1: {"agent-0": [2, 3], "agent-1": [2, 3]},
            2: {"agent-2": [2, 3], "agent-3": [6, 7]},
        }
        figure, axis = plt.subplots()
        try:
            drawn = draw_agent_position_overlay(
                axis,
                positions_by_layer=positions_by_layer,
                layer_specs=specs,
                grid_size=8,
            )
            offsets = [
                tuple(point)
                for collection in axis.collections
                for point in collection.get_offsets()
            ]
            self.assertEqual(drawn, 4)
            self.assertEqual(len(offsets), 4)
            self.assertEqual(len(set(offsets)), 4)
            self.assertEqual(
                [text.get_text() for text in axis.get_legend().get_texts()],
                ["Layer 1 (2)", "Layer 2 (2)"],
            )
        finally:
            plt.close(figure)

    def test_runtime_applies_every_materialized_position_without_fallback(self) -> None:
        class RuntimeAgent:
            def __init__(self, agent_id: str) -> None:
                self.id = agent_id
                self.element_type = "agent"
                self.element_active = True

        abm = simulation_engine_module.ABM(
            grid_size=8,
            subgrid_size=2,
            cell_capacity=1,
            seed=42,
        )
        abm.load_elements([RuntimeAgent("agent-0"), RuntimeAgent("agent-1")])
        processor = simulation_engine_module.processor.__new__(
            simulation_engine_module.processor
        )
        processor.abm = abm

        result = processor._apply_initial_positions(
            {"agent-0": [1, 2], "agent-1": [6, 7]}
        )

        self.assertEqual(result["manual_assigned_count"], 2)
        self.assertEqual(result["auto_assigned_count"], 0)
        self.assertEqual(
            result["assigned"],
            {"agent-0": [1, 2], "agent-1": [6, 7]},
        )


class SpawnArtifactStateTests(unittest.TestCase):
    def test_spawn_state_round_trip_preserves_locked_positions(self) -> None:
        state: dict = {}
        ensure_spawn_design_state(state)
        state.update(
            {
                "abm_spawn_design_locked": True,
                "abm_spawn_seed": 123,
                "abm_spawn_seed_snapshot": 123,
                "abm_spawn_layer_drafts": {
                    "1": {
                        "pattern": PATTERN_LINEAR,
                        "line_preset": "north_edge",
                        "strength": 0.7,
                    }
                },
                "abm_spawn_saved_layer_configs": {
                    "1": {
                        "pattern": PATTERN_LINEAR,
                        "line_preset": "north_edge",
                        "strength": 0.7,
                    }
                },
                "abm_spawn_initial_positions": {"agent-0": [1, 2]},
                "abm_spawn_required_cell_capacity": 1,
                "abm_spawn_shape_cells_by_layer": {1: ((0, 0), (1, 0))},
                "abm_spawn_shape_agent_ids_by_layer": {1: ("agent-0",)},
                "abm_spawn_selected_layer_id": 1,
                "abm_spawn_preview_scope": "all",
            }
        )

        payload = export_spawn_design_state(state)
        restored: dict = {}
        restore_spawn_design_state(restored, payload)

        self.assertTrue(restored["abm_spawn_design_locked"])
        self.assertEqual(restored["abm_spawn_seed"], 123)
        self.assertEqual(
            restored["abm_spawn_initial_positions"],
            {"agent-0": [1, 2]},
        )
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(restored["abm_spawn_required_cell_capacity"], 1)
        self.assertEqual(
            restored["abm_spawn_shape_cells_by_layer"],
            {1: ((0, 0), (1, 0))},
        )
        self.assertEqual(
            restored["abm_spawn_shape_agent_ids_by_layer"],
            {1: ("agent-0",)},
        )
        self.assertEqual(restored["abm_spawn_preview_scope"], "all")


class SpawnDesignAppTests(unittest.TestCase):
    @staticmethod
    def _app_path() -> Path:
        return (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )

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

    def test_spawn_stage_gates_coloring_and_materializes_positions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            with patch.dict(
                os.environ,
                {
                    "MPLCONFIGDIR": str(temp_root / "matplotlib"),
                    "PRE_SIMULATION_PROJECT_ROOT": str(
                        temp_root / "missing-projects"
                    ),
                },
            ):
                app = AppTest.from_file(str(self._app_path()), default_timeout=30)
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Add Layer"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Cluster"
                ).click().run(timeout=30)
                next(
                    button for button in app.button if button.label == "Add Layer"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Add Agent Cluster"
                ).click().run(timeout=30)
                self._complete_agent_grounding(app)
                next(
                    button for button in app.button if button.label == "Lock"
                ).click().run(timeout=30)
                lock_llm_configuration(app)
                app.selectbox(key="grid_subgrid_size").set_value((8, 4)).run(
                    timeout=30
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Lock grid size"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    [
                        widget
                        for widget in app.multiselect
                        if str(widget.key).startswith("subgrid_multiselect_")
                    ],
                    [],
                )
                self.assertTrue(app.button(key="abm_spawn_lock_btn").disabled)

                app.selectbox(key="abm_spawn_pattern_1").set_value("linear").run(
                    timeout=30
                )
                app.selectbox(key="abm_spawn_line_preset_1").set_value(
                    "north_edge"
                ).run(
                    timeout=30
                )
                app.slider(key="abm_spawn_strength_1").set_value(75).run(
                    timeout=30
                )
                app.button(key="abm_spawn_save_layer_1").click().run(timeout=30)
                self.assertEqual([toast.value for toast in app.toast], ["Spawn settings saved for Layer 1."])
                self.assertTrue(app.button(key="abm_spawn_lock_btn").disabled)
                app.number_input(key="abm_spawn_seed").set_value(43).run(timeout=30)
                self.assertEqual(
                    dict(app.session_state["abm_spawn_saved_layer_configs"]),
                    {},
                )
                app.button(key="abm_spawn_save_layer_1").click().run(timeout=30)
                self.assertEqual([toast.value for toast in app.toast], ["Spawn settings saved for Layer 1."])

                app.selectbox(key="abm_spawn_selected_layer_id").set_value(2).run(
                    timeout=30
                )
                app.selectbox(key="abm_spawn_pattern_2").set_value(
                    "circular_ring"
                ).run(timeout=30)
                app.selectbox(key="abm_spawn_circle_anchor_2").set_value(
                    "center"
                ).run(
                    timeout=30
                )
                app.button(key="abm_spawn_save_layer_2").click().run(timeout=30)
                self.assertEqual([toast.value for toast in app.toast], ["Spawn settings saved for Layer 2."])
                self.assertFalse(app.button(key="abm_spawn_lock_btn").disabled)

                app.button(key="abm_spawn_show_all_btn").click().run(timeout=30)
                self.assertEqual([toast.value for toast in app.toast], [])
                self.assertEqual(app.session_state["abm_spawn_preview_scope"], "all")
                app.button(key="abm_spawn_lock_btn").click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertTrue(app.session_state["abm_spawn_design_locked"])
                self.assertIsNotNone(
                    app.session_state["abm_spawn_required_cell_capacity"]
                )
                positions = dict(
                    app.session_state["abm_spawn_initial_positions"]
                )
                self.assertEqual(
                    set(positions),
                    set(app.session_state["agent_descriptors"]),
                )
                self.assertEqual(len(positions), 10)
                self.assertTrue(
                    any(
                        str(widget.key).startswith("subgrid_multiselect_")
                        for widget in app.multiselect
                    )
                )

                app.button(key="abm_spawn_unlock_btn").click().run(timeout=30)

                self.assertFalse(app.session_state["abm_spawn_design_locked"])
                self.assertEqual(
                    dict(app.session_state["abm_spawn_initial_positions"]),
                    {},
                )
                self.assertIsNone(
                    app.session_state["abm_spawn_required_cell_capacity"]
                )
                self.assertEqual(
                    set(app.session_state["abm_spawn_saved_layer_configs"]),
                    {"1", "2"},
                )
                self.assertEqual(
                    [
                        widget
                        for widget in app.multiselect
                        if str(widget.key).startswith("subgrid_multiselect_")
                    ],
                    [],
                )

    def test_spread_controls_are_also_gated_by_spawn_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            with patch.dict(
                os.environ,
                {
                    "MPLCONFIGDIR": str(temp_root / "matplotlib"),
                    "PRE_SIMULATION_PROJECT_ROOT": str(
                        temp_root / "missing-projects"
                    ),
                },
            ):
                app = AppTest.from_file(str(self._app_path()), default_timeout=30)
                app.session_state["_simulation_dashboard_layout_override"] = "Original"
                app.run(timeout=30)
                next(
                    button for button in app.button if button.label == "Add Layer"
                ).click().run(timeout=30)
                next(
                    button for button in app.button if button.label == "Lock"
                ).click().run(timeout=30)
                lock_llm_configuration(app)
                app.selectbox(key="abm_authoring_mode_label").set_value(
                    "Use spread module: Spread Module"
                ).run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Lock grid size"
                ).click().run(timeout=30)

                self.assertFalse(
                    any(
                        widget.label == "Crawl colors"
                        for widget in app.multiselect
                    )
                )
                app.button(key="abm_spawn_lock_btn").click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertTrue(
                    any(
                        widget.label == "Crawl colors"
                        for widget in app.multiselect
                    )
                )
                self.assertEqual(
                    tuple(app.session_state["spread_abm_grid_cache"]),
                    tuple(app.session_state["grid_subgrid_size"]),
                )


if __name__ == "__main__":
    unittest.main()
