from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from tests.fragment_app_test import FragmentAppTest as AppTest

from tests.llm_lock_steps import lock_llm_configuration
from simulation_engine.interface_designs.abm_grid_design_section import (
    _commit_manual_subgrid_color_selection,
    apply_color_to_subgrids,
    render_Grid,
)
from simulation_engine.interface_designs.abm_spawn_design import SpawnLayerSpec


class ManualSubgridBatchColorTests(unittest.TestCase):
    def test_bulk_color_is_atomic_deduplicated_and_side_effect_free(self) -> None:
        original = {subgrid_id: "white" for subgrid_id in range(9)}

        updated = apply_color_to_subgrids(
            original,
            [2, 5, 8, 5],
            "RED",
            total_subgrids=9,
        )

        self.assertEqual(original, {
            subgrid_id: "white" for subgrid_id in range(9)
        })
        self.assertEqual(
            {
                subgrid_id
                for subgrid_id, color in updated.items()
                if color == "red"
            },
            {2, 5, 8},
        )

    def test_invalid_batches_never_change_the_source_map(self) -> None:
        original = {subgrid_id: "white" for subgrid_id in range(4)}
        invalid_cases = (
            ([], "red"),
            ([0, 4], "red"),
            ([-1, 0], "red"),
            ([0], "purple"),
            ([True], "red"),
            ([1.5], "red"),
        )

        for selection, color in invalid_cases:
            with self.subTest(selection=selection, color=color):
                with self.assertRaises(ValueError):
                    apply_color_to_subgrids(
                        original,
                        selection,
                        color,
                        total_subgrids=4,
                    )
                self.assertEqual(
                    original,
                    {subgrid_id: "white" for subgrid_id in range(4)},
                )

    def test_commit_updates_one_dp_marks_unsaved_and_clears_selection(self) -> None:
        selection_key = "subgrid_multiselect_dp-1"
        color_key = "color_select_dp-1"
        session_state = {
            "dp_colors": {
                "dp-1": {subgrid_id: "white" for subgrid_id in range(9)},
                "dp-2": {subgrid_id: "blue" for subgrid_id in range(9)},
            },
            "dp_is_saved": {"dp-1": True, "dp-2": True},
            selection_key: [2, 5, 8],
            color_key: "red",
        }

        changed_count = _commit_manual_subgrid_color_selection(
            session_state,
            dp_id="dp-1",
            selection_key=selection_key,
            color_key=color_key,
            total_subgrids=9,
        )

        self.assertEqual(changed_count, 3)
        self.assertEqual(session_state[selection_key], [])
        self.assertEqual(session_state[color_key], "red")
        self.assertFalse(session_state["dp_is_saved"]["dp-1"])
        self.assertTrue(session_state["dp_is_saved"]["dp-2"])
        self.assertEqual(
            {
                subgrid_id
                for subgrid_id, color in session_state["dp_colors"]["dp-1"].items()
                if color == "red"
            },
            {2, 5, 8},
        )
        self.assertEqual(
            set(session_state["dp_colors"]["dp-2"].values()),
            {"blue"},
        )

        session_state[selection_key] = [2, 8]
        session_state[color_key] = "white"
        _commit_manual_subgrid_color_selection(
            session_state,
            dp_id="dp-1",
            selection_key=selection_key,
            color_key=color_key,
            total_subgrids=9,
        )
        self.assertEqual(session_state["dp_colors"]["dp-1"][2], "white")
        self.assertEqual(session_state["dp_colors"]["dp-1"][5], "red")
        self.assertEqual(session_state["dp_colors"]["dp-1"][8], "white")


class ManualSubgridHighlightTests(unittest.TestCase):
    def test_every_selected_subgrid_gets_the_existing_thick_black_border(self) -> None:
        renderer = render_Grid()
        figure = renderer.render_init_state_dp_grid(
            grid_size=3,
            subgrid_size=1,
            colors={subgrid_id: "white" for subgrid_id in range(9)},
            selected_subgrids=[2, 5, 8],
        )
        try:
            patches = list(figure.axes[0].patches)
            self.assertEqual(len(patches), 9)
            for subgrid_id, rectangle in enumerate(patches):
                if subgrid_id in {2, 5, 8}:
                    self.assertEqual(rectangle.get_linewidth(), 2.5)
                    self.assertEqual(
                        tuple(rectangle.get_edgecolor()),
                        (0.0, 0.0, 0.0, 1.0),
                    )
                else:
                    self.assertEqual(rectangle.get_linewidth(), 0.8)
                    self.assertNotEqual(
                        tuple(rectangle.get_edgecolor()),
                        (0.0, 0.0, 0.0, 1.0),
                    )
        finally:
            plt.close(figure)

    def test_locked_agents_overlay_without_changing_tile_colors_or_borders(
        self,
    ) -> None:
        renderer = render_Grid()
        layer_specs = (
            SpawnLayerSpec(
                layer_id=1,
                layer_key="citizens",
                layer_label="Citizens",
                agent_ids=("agent-0", "agent-1"),
                agent_types=("citizen",),
            ),
            SpawnLayerSpec(
                layer_id=2,
                layer_key="responders",
                layer_label="Responders",
                agent_ids=("agent-2",),
                agent_types=("responder",),
            ),
        )
        figure = renderer.render_init_state_dp_grid(
            grid_size=4,
            subgrid_size=2,
            colors={0: "red", 1: "white", 2: "blue", 3: "yellow"},
            selected_subgrids=[1, 3],
            spawn_position_rows=(
                (1, "agent-0", 1, 1),
                (1, "agent-1", 1, 1),
                (2, "agent-2", 3, 3),
            ),
            spawn_layer_specs=layer_specs,
        )
        try:
            axis = figure.axes[0]
            self.assertEqual(len(axis.patches), 4)
            self.assertEqual(
                [patch.get_linewidth() for patch in axis.patches],
                [0.8, 2.5, 0.8, 2.5],
            )
            self.assertEqual(
                sum(
                    len(collection.get_offsets())
                    for collection in axis.collections
                ),
                3,
            )
            self.assertEqual(
                [text.get_text() for text in axis.get_legend().get_texts()],
                ["Layer 1 (2)", "Layer 2 (1)"],
            )
        finally:
            plt.close(figure)


class ManualSubgridAppTests(unittest.TestCase):
    def test_manual_multiselect_requires_apply_and_does_not_change_payload_shape(
        self,
    ) -> None:
        app_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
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
                    if button.label == "Lock"
                ).click().run(timeout=30)
                lock_llm_configuration(app)
                app.selectbox(key="grid_subgrid_size").select((8, 4)).run(
                    timeout=30
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Lock grid size"
                ).click().run(timeout=30)
                next(
                    button
                    for button in app.button
                    if button.label == "Lock Spawn Design"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                dp_id = app.session_state["decision_points"][0]["id"]
                selection_key = f"subgrid_multiselect_{dp_id}"
                color_key = f"color_select_{dp_id}"
                apply_key = f"apply_color_{dp_id}"
                save_key = f"save_button_{dp_id}"

                multiselect = app.multiselect(key=selection_key)
                self.assertEqual(multiselect.value, [])
                self.assertEqual(
                    multiselect.options,
                    [
                        "Subgrid 0",
                        "Subgrid 1",
                        "Subgrid 2",
                        "Subgrid 3",
                    ],
                )
                self.assertTrue(app.button(key=apply_key).disabled)

                app.button(key=save_key).click().run(timeout=30)
                self.assertTrue(app.session_state["dp_is_saved"][dp_id])
                original_colors = dict(
                    app.session_state["dp_colors"][dp_id]
                )

                app.multiselect(key=selection_key).set_value([0, 2]).run(
                    timeout=30
                )
                self.assertEqual(
                    dict(app.session_state["dp_colors"][dp_id]),
                    original_colors,
                )
                self.assertTrue(app.session_state["dp_is_saved"][dp_id])
                self.assertFalse(app.button(key=apply_key).disabled)

                app.selectbox(key=color_key).select("red").run(timeout=30)
                self.assertEqual(
                    dict(app.session_state["dp_colors"][dp_id]),
                    original_colors,
                )
                self.assertTrue(app.session_state["dp_is_saved"][dp_id])

                app.button(key=apply_key).click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    dict(app.session_state["dp_colors"][dp_id]),
                    {
                        0: "red",
                        1: "white",
                        2: "red",
                        3: "white",
                    },
                )
                self.assertFalse(app.session_state["dp_is_saved"][dp_id])
                self.assertEqual(
                    app.multiselect(key=selection_key).value,
                    [],
                )
                self.assertEqual(app.selectbox(key=color_key).value, "red")
                self.assertTrue(app.button(key=apply_key).disabled)

                app.button(key=save_key).click().run(timeout=30)
                app.multiselect(key=selection_key).set_value([1, 3]).run(
                    timeout=30
                )
                next(
                    button
                    for button in app.button
                    if button.label == "Lock ABM Design"
                ).click().run(timeout=30)

                self.assertEqual(list(app.exception), [])
                self.assertTrue(app.multiselect(key=selection_key).disabled)
                self.assertTrue(app.button(key=apply_key).disabled)
                locked_payload = app.session_state["locked_abm_payload"]
                self.assertEqual(
                    locked_payload["dp_colors"][1],
                    {
                        0: "red",
                        1: "white",
                        2: "red",
                        3: "white",
                    },
                )
                self.assertNotIn("subgrid_multiselect", str(locked_payload))

    def test_spread_seed_slider_contract_remains_present(self) -> None:
        source_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "abm_grid_design_section.py"
        )
        source = source_path.read_text(encoding="utf-8")
        self.assertRegex(
            source,
            r'(?s)st\.slider\(\s*"Subgrid".{0,500}'
            r'key="spread_abm_selected_subgrid"',
        )

    def test_spread_result_is_horizontal_and_seed_preview_remains(self) -> None:
        source_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "abm_grid_design_section.py"
        )
        source = source_path.read_text(encoding="utf-8")

        self.assertIn('st.caption("Seed Grid Preview")', source)
        self.assertIn('alt_text="Spread seed grid preview"', source)
        self.assertIn("_render_cached_abm_grid(", source)
        self.assertRegex(
            source,
            r"result_preview_col,\s*result_gif_col\s*=\s*"
            r'st\.columns\(2,\s*gap="large"\)',
        )
        self.assertIn('key="spread_abm_preview_decision_point"', source)
        self.assertIn('alt_text="Spread result GIF preview"', source)


if __name__ == "__main__":
    unittest.main()
