from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from simulation_engine.spread_modules.base_module import (
    LayerSpec,
    SpreadRunRequest,
    SpreadRunResult,
)
from simulation_engine.spread_modules.implementations.random_activation_module import (
    PICK_DISTRIBUTIONS,
    RandomActivationRequest,
    _build_pick_weights,
    _run_random_activation,
)
from simulation_engine.spread_modules.integration_helpers import build_demo_request
from simulation_engine.spread_modules.spread_registry import (
    DEFAULT_SPREAD_MODULE_ID,
    default_params_for_module,
    get_spread_module_spec,
    list_spread_module_specs,
    normalize_module_params,
    request_builder_for_module,
    run_spread_module,
    transition_parameter_kinds_for_module,
)


MODULE_ID = "random_activation"


def make_layers(colors: list[str]) -> list[LayerSpec]:
    layers = [LayerSpec(layer_id="white", label="White", render_color="white")]
    for color in colors:
        layers.append(LayerSpec(layer_id=color, label=color.title(), render_color=color))
    return layers


def transition_keys(colors: list[str]) -> list[str]:
    chain = ["white"] + list(colors)
    return [f"{chain[i]}_to_{chain[i + 1]}" for i in range(len(chain) - 1)]


def make_request(**overrides) -> RandomActivationRequest:
    colors = overrides.pop("colors", ["yellow", "red", "blue"])
    keys = transition_keys(colors)
    values = dict(
        grid_size=100,
        subgrid_size=10,
        seed=9,
        layers=make_layers(colors),
        initial_seed_subgrid_ids=[],
        layer_delays={},
        layer_spread_probabilities={key: 0.3 for key in keys},
        activation_thresholds={},
        steps=20,
        bias_direction="none",
        bias_strength=0.0,
        pool_size=0,
        pick_distribution="uniform",
        pick_strength=0.5,
    )
    values.update(overrides)
    return RandomActivationRequest(**values)


class RandomActivationRegistryTests(unittest.TestCase):
    def test_registry_lists_both_modules_with_default_first(self):
        self.assertEqual(
            [module_spec.module_id for module_spec in list_spread_module_specs()],
            [DEFAULT_SPREAD_MODULE_ID, MODULE_ID],
        )

    def test_module_defaults_match_schema(self):
        self.assertEqual(
            default_params_for_module(MODULE_ID),
            {
                "steps": 24,
                "pool_size": 0,
                "pick_distribution": "uniform",
                "pick_strength": 0.5,
            },
        )

    def test_module_hooks_are_registered(self):
        self.assertIsNotNone(request_builder_for_module(MODULE_ID))
        self.assertEqual(
            transition_parameter_kinds_for_module(MODULE_ID),
            ("probability",),
        )

    def test_default_module_keeps_full_contract(self):
        self.assertIsNone(request_builder_for_module(DEFAULT_SPREAD_MODULE_ID))
        self.assertIsNone(
            transition_parameter_kinds_for_module(DEFAULT_SPREAD_MODULE_ID)
        )
        self.assertEqual(
            default_params_for_module(DEFAULT_SPREAD_MODULE_ID),
            {"steps": 18, "bias_direction": "E", "bias_strength": 0.5},
        )

    def test_normalize_module_params_for_both_schemas(self):
        self.assertEqual(
            normalize_module_params(MODULE_ID, {"steps": "7", "pick_strength": "0.25"}),
            {
                "steps": 7,
                "pool_size": 0,
                "pick_distribution": "uniform",
                "pick_strength": 0.25,
            },
        )
        self.assertEqual(
            normalize_module_params(
                DEFAULT_SPREAD_MODULE_ID, {"steps": 5, "bias_direction": "N"}
            ),
            {"steps": 5, "bias_direction": "N", "bias_strength": 0.5},
        )
        with self.assertRaises(ValueError):
            normalize_module_params(MODULE_ID, {"bias_direction": "E"})


class RandomActivationBehaviorTests(unittest.TestCase):
    def test_same_seed_replays_identically(self):
        first = _run_random_activation(make_request())
        second = _run_random_activation(make_request())
        self.assertEqual(first.frames, second.frames)
        self.assertEqual(first.summary, second.summary)

    def test_every_change_advances_exactly_one_adjacent_rank(self):
        result = _run_random_activation(make_request(steps=12))
        ranks = {
            str(layer.layer_id): index for index, layer in enumerate(result.layers)
        }
        for previous, current in zip(result.frames, result.frames[1:]):
            for subgrid_id in current.changed_subgrid_ids:
                previous_rank = ranks[previous.subgrid_states[subgrid_id]]
                current_rank = ranks[current.subgrid_states[subgrid_id]]
                self.assertEqual(current_rank, previous_rank + 1)

    def test_no_same_step_cascade(self):
        result = _run_random_activation(
            make_request(
                colors=["yellow", "red"],
                layer_spread_probabilities={
                    "white_to_yellow": 1.0,
                    "yellow_to_red": 1.0,
                },
                steps=2,
            )
        )
        self.assertEqual(
            result.frames[1].layer_counts, {"white": 0, "yellow": 100, "red": 0}
        )
        self.assertEqual(
            result.frames[2].layer_counts, {"white": 0, "yellow": 0, "red": 100}
        )

    def test_colors_never_appear_outside_pool(self):
        pool_size = 15
        result = _run_random_activation(
            make_request(pool_size=pool_size, steps=30)
        )
        self.assertLessEqual(len(result.summary.ever_changed_subgrid_ids), pool_size)
        final_frame = result.frames[-1]
        colored_ids = {
            subgrid_id
            for subgrid_id, layer_id in final_frame.subgrid_states.items()
            if layer_id != "white"
        }
        self.assertTrue(
            colored_ids <= set(result.summary.ever_changed_subgrid_ids)
        )

    def test_zero_probability_stops_immediately(self):
        result = _run_random_activation(
            make_request(
                layer_spread_probabilities={
                    key: 0.0 for key in transition_keys(["yellow", "red", "blue"])
                }
            )
        )
        self.assertEqual(result.summary.total_changed_subgrid_events, 0)
        self.assertEqual(
            result.frames[-1].layer_counts,
            {"white": 100, "yellow": 0, "red": 0, "blue": 0},
        )

    def test_full_probability_uniform_advances_one_rank_per_step(self):
        result = _run_random_activation(
            make_request(
                layer_spread_probabilities={
                    key: 1.0 for key in transition_keys(["yellow", "red", "blue"])
                },
                steps=3,
            )
        )
        self.assertEqual(
            result.frames[3].layer_counts,
            {"white": 0, "yellow": 0, "red": 0, "blue": 100},
        )

    def test_pick_weights_shapes(self):
        uniform = _build_pick_weights(
            subgrids_per_side=5,
            total_subgrids=25,
            pick_distribution="uniform",
            pick_strength=1.0,
        )
        self.assertEqual(set(uniform.values()), {1.0})

        center = _build_pick_weights(
            subgrids_per_side=5,
            total_subgrids=25,
            pick_distribution="center_weighted",
            pick_strength=1.0,
        )
        self.assertAlmostEqual(center[12], 1.0)
        self.assertLess(center[0], 0.01)

        edge = _build_pick_weights(
            subgrids_per_side=5,
            total_subgrids=25,
            pick_distribution="edge_weighted",
            pick_strength=1.0,
        )
        self.assertAlmostEqual(edge[12], 0.0)
        self.assertGreater(edge[0], 0.99)

        flat_center = _build_pick_weights(
            subgrids_per_side=5,
            total_subgrids=25,
            pick_distribution="center_weighted",
            pick_strength=0.0,
        )
        self.assertEqual(set(flat_center.values()), {1.0})

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            _run_random_activation(make_request(grid_size=100, subgrid_size=7))
        with self.assertRaises(ValueError):
            _run_random_activation(
                make_request(layers=[LayerSpec("yellow", "Yellow", "yellow")])
            )
        with self.assertRaises(ValueError):
            _run_random_activation(make_request(layer_spread_probabilities={}))
        with self.assertRaises(ValueError):
            _run_random_activation(make_request(pool_size=-1))
        with self.assertRaises(ValueError):
            _run_random_activation(make_request(pick_distribution="diagonal"))
        with self.assertRaises(ValueError):
            _run_random_activation(make_request(pick_strength=1.5))
        with self.assertRaises(ValueError):
            _run_random_activation(make_request(initial_seed_subgrid_ids=[999]))

    def test_plain_contract_request_runs_with_defaults(self):
        request = SpreadRunRequest(
            grid_size=100,
            subgrid_size=10,
            seed=9,
            layers=make_layers(["yellow", "red"]),
            initial_seed_subgrid_ids=[],
            layer_delays={},
            layer_spread_probabilities={
                "white_to_yellow": 1.0,
                "yellow_to_red": 1.0,
            },
            activation_thresholds={},
            steps=2,
            bias_direction="none",
            bias_strength=0.0,
        )
        result = run_spread_module(MODULE_ID, request)
        self.assertEqual(
            result.frames[2].layer_counts, {"white": 0, "yellow": 0, "red": 100}
        )


class RandomActivationRequestBuildingTests(unittest.TestCase):
    def test_build_demo_request_uses_module_request_builder(self):
        request = build_demo_request(
            module_id=MODULE_ID,
            grid_size=100,
            subgrid_size=10,
            seed=9,
            crawl_colors=["yellow", "red", "blue"],
            initial_seed_subgrid_ids=[4],
            module_params={
                "steps": 12,
                "pool_size": 40,
                "pick_distribution": "center_weighted",
                "pick_strength": 0.8,
            },
            transition_spread_probabilities={"white_to_yellow": 0.9},
        )
        self.assertIsInstance(request, RandomActivationRequest)
        self.assertEqual(request.pool_size, 40)
        self.assertEqual(request.pick_distribution, "center_weighted")
        self.assertEqual(request.pick_strength, 0.8)
        self.assertEqual(request.steps, 12)
        self.assertEqual(request.bias_direction, "none")
        self.assertEqual(request.bias_strength, 0.0)
        self.assertEqual(
            request.layer_spread_probabilities["white_to_yellow"], 0.9
        )
        self.assertEqual(request.layer_spread_probabilities["yellow_to_red"], 0.70)
        result = run_spread_module(MODULE_ID, request)
        self.assertEqual(result.module_id, MODULE_ID)
        self.assertIsInstance(result, SpreadRunResult)

    def test_build_demo_request_keeps_default_module_contract(self):
        request = build_demo_request(
            module_id=DEFAULT_SPREAD_MODULE_ID,
            grid_size=100,
            subgrid_size=10,
            seed=9,
            crawl_colors=["yellow", "red"],
            initial_seed_subgrid_ids=[],
            module_params={"steps": 5, "bias_direction": "N", "bias_strength": 0.25},
        )
        self.assertEqual(type(request), SpreadRunRequest)
        self.assertEqual(request.steps, 5)
        self.assertEqual(request.bias_direction, "N")
        self.assertEqual(request.bias_strength, 0.25)

    def test_default_module_still_runs_through_registry(self):
        request = build_demo_request(
            module_id=DEFAULT_SPREAD_MODULE_ID,
            grid_size=10,
            subgrid_size=5,
            seed=9,
            crawl_colors=["yellow"],
            initial_seed_subgrid_ids=[0],
            module_params={"steps": 3},
        )
        result = run_spread_module(DEFAULT_SPREAD_MODULE_ID, request)
        self.assertEqual(result.module_id, DEFAULT_SPREAD_MODULE_ID)
        self.assertGreaterEqual(len(result.frames), 2)

    def test_module_spec_metadata_is_clean(self):
        module_spec = get_spread_module_spec(MODULE_ID)
        self.assertEqual(module_spec.display_name, "Random Activation")
        self.assertNotIn("emoji", module_spec.description.lower())
        declared_options = next(
            param.options
            for param in module_spec.parameter_schema
            if param.key == "pick_distribution"
        )
        self.assertEqual(tuple(declared_options), PICK_DISTRIBUTIONS)


HARNESS = Path(__file__).resolve().parent / "fixtures" / "abm_fragment_harness.py"
RANDOM_ACTIVATION_MODE_LABEL = "Use spread module: Random Activation"


def _session_has(app_test: AppTest, key: str) -> bool:
    try:
        app_test.session_state[key]
        return True
    except KeyError:
        return False


class RandomActivationUiFlowTests(unittest.TestCase):
    def test_random_activation_option_runs_through_abm_design_section(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(
                os.environ,
                {"MPLCONFIGDIR": str(Path(temp_dir) / "matplotlib")},
            ):
                app = AppTest.from_file(str(HARNESS), default_timeout=60).run(
                    timeout=60
                )
                self.assertEqual(list(app.exception), [])

                mode_options = list(
                    app.selectbox(key="abm_authoring_mode_label").options
                )
                self.assertIn(RANDOM_ACTIVATION_MODE_LABEL, mode_options)

                next(
                    button
                    for button in app.button
                    if button.label == "Lock grid size"
                ).click().run(timeout=60)
                app.button(key="abm_spawn_save_layer_1").click().run(timeout=60)
                app.button(key="abm_spawn_lock_btn").click().run(timeout=60)
                self.assertEqual(list(app.exception), [])

                app.selectbox(key="abm_authoring_mode_label").set_value(
                    RANDOM_ACTIVATION_MODE_LABEL
                ).run(timeout=60)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(
                    app.session_state["abm_authoring_mode"],
                    "spread:random_activation",
                )

                app.multiselect(key="spread_abm_crawl_colors_widget").set_value(
                    ["yellow", "red", "blue"]
                ).run(timeout=60)
                self.assertEqual(list(app.exception), [])

                self.assertTrue(
                    _session_has(app, "spread_abm_param_random_activation_steps")
                )
                self.assertTrue(
                    _session_has(app, "spread_abm_param_random_activation_pool_size")
                )
                self.assertTrue(
                    _session_has(app, "spread_abm_param_random_activation_pick_distribution")
                )
                self.assertTrue(
                    _session_has(app, "spread_abm_param_random_activation_pick_strength")
                )
                self.assertFalse(
                    _session_has(app, "spread_abm_param_random_activation_bias_direction")
                )
                self.assertTrue(
                    _session_has(app, "spread_abm_transition_probability_white_to_yellow")
                )
                self.assertFalse(
                    _session_has(app, "spread_abm_transition_delay_white_to_yellow")
                )
                self.assertFalse(
                    _session_has(app, "spread_abm_transition_threshold_white_to_yellow")
                )

                run_button = next(
                    button
                    for button in app.button
                    if button.label == "Run spread"
                )
                run_button.click().run(timeout=60)
                self.assertEqual(list(app.exception), [])
                self.assertIsNone(app.session_state["spread_abm_last_error"])
                result = app.session_state["spread_abm_result"]
                self.assertIsNotNone(result)
                self.assertEqual(result.module_id, MODULE_ID)
                self.assertGreaterEqual(len(result.frames), 2)


if __name__ == "__main__":
    unittest.main()
