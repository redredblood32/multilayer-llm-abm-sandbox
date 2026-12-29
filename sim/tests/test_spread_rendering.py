from __future__ import annotations

import io
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from PIL import Image

from simulation_engine.interface_designs.abm_grid_design_section import (
    _spread_agent_figure_decorator,
)
from simulation_engine.interface_designs.abm_spawn_design import SpawnLayerSpec
from simulation_engine.spread_modules.base_module import (
    LayerSpec,
    SpreadFrame,
    SpreadGridSpec,
    SpreadRunRequest,
    SpreadRunResult,
    SpreadRunSummary,
)
from simulation_engine.spread_modules.integration_helpers import (
    run_spread_demo_with_optional_gif,
)
from simulation_engine.spread_modules.render_result import (
    build_spread_result_gif,
    render_spread_frame_figure,
)


def _spread_result() -> SpreadRunResult:
    grid_spec = SpreadGridSpec(
        grid_size=2,
        subgrid_size=1,
        subgrids_per_side=2,
        total_subgrids=4,
    )
    layers = [
        LayerSpec("white", "White", "white"),
        LayerSpec("red", "Red", "red"),
    ]
    frames = [
        SpreadFrame(
            step_index=0,
            subgrid_states={0: "red", 1: "white", 2: "white", 3: "white"},
            subgrid_colors={0: "red", 1: "white", 2: "white", 3: "white"},
            changed_subgrid_ids=[],
            layer_counts={"white": 3, "red": 1},
        ),
        SpreadFrame(
            step_index=1,
            subgrid_states={0: "red", 1: "red", 2: "white", 3: "white"},
            subgrid_colors={0: "red", 1: "red", 2: "white", 3: "white"},
            changed_subgrid_ids=[1],
            layer_counts={"white": 2, "red": 2},
        ),
    ]
    return SpreadRunResult(
        module_id="spread_module_one",
        grid_spec=grid_spec,
        layers=layers,
        frames=frames,
        summary=SpreadRunSummary(
            total_steps=1,
            total_frames=2,
            total_changed_subgrid_events=1,
            ever_changed_subgrid_ids=(1,),
            seeded_subgrid_ids=(0,),
            final_highest_layer_subgrid_ids=(0, 1),
            final_layer_counts={"white": 2, "red": 2},
            last_changed_step_index=1,
        ),
    )


def _spread_request() -> SpreadRunRequest:
    return SpreadRunRequest(
        grid_size=2,
        subgrid_size=1,
        seed=9,
        layers=[
            LayerSpec("white", "White", "white"),
            LayerSpec("red", "Red", "red"),
        ],
        initial_seed_subgrid_ids=[0],
        layer_delays={"white_to_red": 0},
        layer_spread_probabilities={"white_to_red": 1.0},
        activation_thresholds={"white_to_red": 0.0},
        steps=1,
        bias_direction="none",
        bias_strength=0.0,
    )


class SpreadRenderingTests(unittest.TestCase):
    def test_agent_overlay_is_applied_to_every_gif_frame(self) -> None:
        result = _spread_result()
        layer_specs = (
            SpawnLayerSpec(
                layer_id=1,
                layer_key="layer-1",
                layer_label="Layer 1",
                agent_ids=("agent-0", "agent-1"),
                agent_types=("resident",),
            ),
        )
        decorator = _spread_agent_figure_decorator(
            spawn_position_rows=(
                (1, "agent-0", 0, 0),
                (1, "agent-1", 1, 1),
            ),
            spawn_layer_specs=layer_specs,
            grid_size=2,
        )
        self.assertIsNotNone(decorator)

        fixed_offsets = []
        figures = [
            render_spread_frame_figure(frame, result.grid_spec)
            for frame in result.frames
        ]
        try:
            for figure in figures:
                decorator(figure)
                fixed_offsets.append(
                    [
                        tuple(point)
                        for collection in figure.axes[0].collections
                        for point in collection.get_offsets()
                    ]
                )
            self.assertEqual(fixed_offsets[0], fixed_offsets[1])
            self.assertEqual(len(fixed_offsets[0]), 2)
        finally:
            for figure in figures:
                plt.close(figure)

        decorated_frame_count = 0

        def counting_decorator(figure) -> None:
            nonlocal decorated_frame_count
            decorated_frame_count += 1
            decorator(figure)

        decorated_gif = build_spread_result_gif(
            result,
            fps=4,
            dpi=72,
            figure_decorator=counting_decorator,
        )
        plain_gif = build_spread_result_gif(result, fps=4, dpi=72)
        try:
            self.assertEqual(decorated_frame_count, len(result.frames))
            self.assertNotEqual(decorated_gif.gif_bytes, plain_gif.gif_bytes)
            with Image.open(io.BytesIO(decorated_gif.gif_bytes)) as image:
                self.assertEqual(image.n_frames, len(result.frames))
        finally:
            for rendered_gif in (decorated_gif, plain_gif):
                if rendered_gif.temp_path:
                    Path(rendered_gif.temp_path).unlink(missing_ok=True)

    def test_no_agent_overlay_still_generates_a_gif(self) -> None:
        result = _spread_result()
        self.assertIsNone(
            _spread_agent_figure_decorator(
                spawn_position_rows=(),
                spawn_layer_specs=(),
                grid_size=2,
            )
        )
        rendered_gif = build_spread_result_gif(result, fps=4, dpi=72)
        try:
            self.assertEqual(rendered_gif.frame_count, len(result.frames))
            self.assertTrue(rendered_gif.gif_bytes)
        finally:
            if rendered_gif.temp_path:
                Path(rendered_gif.temp_path).unlink(missing_ok=True)

    def test_overlay_failure_preserves_the_spread_result(self) -> None:
        expected_result = _spread_result()

        def failing_decorator(_figure) -> None:
            raise RuntimeError("agent overlay failed")

        with patch(
            "simulation_engine.spread_modules.integration_helpers.run_spread_module",
            return_value=expected_result,
        ):
            result, rendered_gif, gif_error = run_spread_demo_with_optional_gif(
                _spread_request(),
                fps=4,
                dpi=72,
                figure_decorator=failing_decorator,
            )

        self.assertIs(result, expected_result)
        self.assertIsNone(rendered_gif)
        self.assertIn("agent overlay failed", str(gif_error))


if __name__ == "__main__":
    unittest.main()
