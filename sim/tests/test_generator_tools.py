from __future__ import annotations

import json
import unittest
from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from simulation_engine.sub_agents.generator_tools import (
    GeneratorToolError,
    Generator_tool_box,
)


class GeneratorToolBoxTests(unittest.TestCase):
    def setUp(self):
        self.toolbox = Generator_tool_box()

    def route(
        self,
        internal_tool_type,
        request_type,
        DP_assignment,
        request_value=None,
    ):
        return json.loads(
            self.toolbox.tool_to_route(
                internal_tool_type,
                request_type,
                DP_assignment,
                request_value,
            )
        )

    def set_trend(self, DP_assignment, request_value):
        return self.route(
            "trend_track",
            "set",
            DP_assignment,
            request_value,
        )

    def test_exact_contract_and_module_assigned_observation_ids(self):
        first = self.set_trend(
            1,
            {"crime_rate": 10, "population": 100},
        )
        self.assertEqual(first["DP_assignment"], 1)
        self.assertEqual(
            first["tracking_data"],
            {
                "long_horizon": None,
                "mid_horizon": None,
                "short_horizon": None,
            },
        )
        self.assertEqual(
            self.toolbox.raw_values_horizon[0]["DP_assignment"],
            "DP1_1",
        )

        second = self.set_trend(
            1,
            {"crime_rate": 12, "population": 100},
        )
        self.assertEqual(
            self.toolbox.raw_values_horizon[1]["DP_assignment"],
            "DP1_2",
        )
        self.assertEqual(
            second["tracking_data"]["long_horizon"],
            {
                "beginning_decision_point": "DP1_1",
                "last_decision_point": "DP1_2",
                "values": {
                    "crime_rate": "increased",
                    "population": "has not changed",
                },
            },
        )
        self.assertIsNone(second["tracking_data"]["mid_horizon"])
        self.assertEqual(
            second["tracking_data"]["short_horizon"],
            second["tracking_data"]["long_horizon"],
        )

        third = self.set_trend(
            2,
            {"crime_rate": 11, "population": 110},
        )
        self.assertEqual(
            self.toolbox.raw_values_horizon[2]["DP_assignment"],
            "DP2_1",
        )
        self.assertEqual(
            list(third["tracking_data"]),
            ["long_horizon", "mid_horizon", "short_horizon"],
        )
        self.assertEqual(
            third["tracking_data"]["mid_horizon"]["values"],
            {
                "crime_rate": "decreased",
                "population": "increased",
            },
        )

    def test_horizon_math_uses_odd_and_even_lower_medians(self):
        values = [10, 20, 15, 18]
        for DP_assignment, value in enumerate(values, start=1):
            result = self.set_trend(DP_assignment, {"value": value})

        tracking_data = result["tracking_data"]
        self.assertEqual(
            tracking_data["long_horizon"]["values"]["value"],
            "increased",
        )
        self.assertEqual(
            tracking_data["mid_horizon"]["beginning_decision_point"],
            "DP2_1",
        )
        self.assertEqual(
            tracking_data["mid_horizon"]["values"]["value"],
            "decreased",
        )
        self.assertEqual(
            tracking_data["short_horizon"]["values"]["value"],
            "increased",
        )

        result = self.set_trend(5, {"value": 14})
        tracking_data = result["tracking_data"]
        self.assertEqual(
            tracking_data["mid_horizon"]["beginning_decision_point"],
            "DP3_1",
        )
        self.assertEqual(
            tracking_data["mid_horizon"]["values"]["value"],
            "decreased",
        )

    def test_corrupt_middle_observation_is_averaged_from_neighbours(self):
        self.set_trend(1, {"crime_rate": 10, "population": 100})
        self.set_trend(1, {"crime_rate": "unknown"})
        result = self.set_trend(
            2,
            {"crime_rate": 14, "population": 120},
        )

        self.assertEqual(
            self.toolbox.raw_values_horizon[1],
            {
                "decision_point": 1,
                "observation": 2,
                "DP_assignment": "DP1_2",
                "values": "could not be gathered",
            },
        )
        self.assertEqual(
            result["tracking_data"]["mid_horizon"],
            {
                "beginning_decision_point": "DP1_2",
                "last_decision_point": "DP2_1",
                "values": {
                    "crime_rate": "increased",
                    "population": "increased",
                },
            },
        )
        self.assertEqual(
            result["tracking_data"]["short_horizon"],
            result["tracking_data"]["mid_horizon"],
        )

    def test_consecutive_corrupt_observations_use_nearest_valid_neighbours(self):
        self.set_trend(1, {"crime_rate": 10})
        self.set_trend(1, None)
        self.set_trend(1, {"crime_rate": False})
        result = self.set_trend(2, {"crime_rate": 18})

        self.assertEqual(
            result["tracking_data"]["mid_horizon"][
                "beginning_decision_point"
            ],
            "DP1_2",
        )
        self.assertEqual(
            result["tracking_data"]["mid_horizon"]["values"],
            {"crime_rate": "increased"},
        )
        self.assertEqual(
            result["tracking_data"]["short_horizon"][
                "beginning_decision_point"
            ],
            "DP1_3",
        )

    def test_unrecoverable_corrupt_boundary_returns_clean_raw_chain(self):
        self.set_trend(1, {"crime_rate": 10})
        result = self.set_trend(2, {"crime_rate": "unknown"})

        for horizon_name in ("long_horizon", "short_horizon"):
            horizon = result["tracking_data"][horizon_name]
            self.assertEqual(horizon["values"], "could not be calculated")
            self.assertEqual(
                horizon["raw_values_horizon"],
                self.toolbox.raw_values_horizon,
            )
            json.dumps(horizon["raw_values_horizon"], allow_nan=False)

        first_corrupt = Generator_tool_box()
        first_corrupt.tool_to_route(
            "trend_track",
            "set",
            1,
            {"crime_rate": "unknown"},
        )
        result = json.loads(
            first_corrupt.tool_to_route(
                "trend_track",
                "set",
                2,
                {"crime_rate": 8},
            )
        )
        self.assertEqual(
            result["tracking_data"]["long_horizon"]["values"],
            "could not be calculated",
        )

    def test_invalid_trend_values_are_recorded_as_corrupt_observations(self):
        invalid_values = (
            None,
            {},
            {"value": "bad"},
            {"value": True},
            {"value": float("nan")},
            {"value": float("inf")},
            {"value": Fraction(1, 3)},
            {1: 4},
            {"": 4},
            {"value": object()},
        )

        for request_value in invalid_values:
            with self.subTest(request_value=request_value):
                toolbox = Generator_tool_box()
                result = json.loads(
                    toolbox.tool_to_route(
                        "trend_track",
                        "set",
                        1,
                        request_value,
                    )
                )
                self.assertNotIn("error", result["tracking_data"])
                self.assertEqual(
                    toolbox.raw_values_horizon[0]["values"],
                    "could not be gathered",
                )
                self.assertEqual(
                    toolbox.raw_values_horizon[0]["DP_assignment"],
                    "DP1_1",
                )

    def test_mismatched_variable_set_is_a_corrupt_observation(self):
        self.set_trend(1, {"crime_rate": 10, "population": 100})
        self.set_trend(2, {"crime_rate": 11})

        self.assertEqual(
            self.toolbox.raw_values_horizon[-1]["values"],
            "could not be gathered",
        )

    def test_chronology_assigns_suffixes_allows_gaps_and_rejects_older_DP(self):
        self.set_trend(1, {"value": 1})
        self.set_trend(1, {"value": 2})
        self.set_trend(3, {"value": 3})

        self.assertEqual(
            [
                record["DP_assignment"]
                for record in self.toolbox.raw_values_horizon
            ],
            ["DP1_1", "DP1_2", "DP3_1"],
        )

        state_before = deepcopy(self.toolbox.raw_values_horizon)
        horizons_before = self.toolbox.trend_track("get")
        result = self.set_trend(2, {"value": 4})

        self.assertIn("error", result["tracking_data"])
        self.assertEqual(self.toolbox.raw_values_horizon, state_before)
        self.assertEqual(self.toolbox.trend_track("get"), horizons_before)

    def test_invalid_DP_identifiers_return_safe_errors_without_mutation(self):
        for DP_assignment in (None, 0, -1, True, 1.5, "1", object()):
            with self.subTest(DP_assignment=DP_assignment):
                toolbox = Generator_tool_box()
                result = json.loads(
                    toolbox.tool_to_route(
                        "trend_track",
                        "set",
                        DP_assignment,
                        {"value": 1},
                    )
                )
                self.assertIsNone(result["DP_assignment"])
                self.assertIn("error", result["tracking_data"])
                self.assertEqual(toolbox.raw_values_horizon, [])

    def test_trend_write_is_atomic_when_serialization_preflight_fails(self):
        with patch(
            "simulation_engine.sub_agents.generator_tools.json.dumps",
            side_effect=TypeError("forced failure"),
        ):
            with self.assertRaises(GeneratorToolError):
                self.toolbox.trend_track("set", 1, {"value": 1})

        self.assertEqual(self.toolbox.raw_values_horizon, [])
        self.assertEqual(
            self.toolbox.trend_track("get"),
            {
                "long_horizon": None,
                "mid_horizon": None,
                "short_horizon": None,
            },
        )

    def test_snapshot_is_latest_only_free_form_and_defensively_copied(self):
        initial = self.route("snap", "get", 1)
        self.assertIsNone(initial["tracking_data"])

        source = {
            "summary": "first",
            "mixed": [1, "two", {"three": True}],
        }
        stored = self.toolbox.snapshot("set", 1, source)
        source["mixed"].append("caller mutation")
        stored["values"]["mixed"].append("returned mutation")

        self.assertEqual(
            self.toolbox.snapshot("get"),
            {
                "DP_assignment": 1,
                "values": {
                    "summary": "first",
                    "mixed": [1, "two", {"three": True}],
                },
            },
        )

        self.route("snap", "set", 2, "latest free-form note")
        self.assertEqual(len(self.toolbox.raw_values_snapshot), 1)
        self.assertEqual(
            self.toolbox.snapshot("get"),
            {
                "DP_assignment": 2,
                "values": "latest free-form note",
            },
        )

    def test_invalid_snapshot_retains_previous_snapshot(self):
        self.toolbox.snapshot("set", 1, {"summary": "valid"})
        previous = self.toolbox.snapshot("get")

        result = self.route("snap", "set", 2, {"bad": object()})

        self.assertIn("error", result["tracking_data"])
        self.assertEqual(self.toolbox.snapshot("get"), previous)

    def test_snapshot_rejects_older_DP_without_mutation(self):
        self.toolbox.snapshot("set", 3, {"summary": "current"})
        previous = self.toolbox.snapshot("get")

        result = self.route(
            "snap",
            "set",
            2,
            {"summary": "older"},
        )

        self.assertIn("error", result["tracking_data"])
        self.assertEqual(self.toolbox.snapshot("get"), previous)

    def test_snapshot_write_is_atomic_when_serialization_fails(self):
        self.toolbox.snapshot("set", 1, {"summary": "valid"})
        previous = self.toolbox.snapshot("get")

        with patch(
            "simulation_engine.sub_agents.generator_tools.json.dumps",
            side_effect=TypeError("forced failure"),
        ):
            with self.assertRaises(GeneratorToolError):
                self.toolbox.snapshot("set", 2, {"summary": "new"})

        self.assertEqual(self.toolbox.snapshot("get"), previous)

    def test_router_errors_are_structured_and_unexpected_errors_propagate(self):
        unknown = self.route("unknown", "get", 1)
        self.assertIn("error", unknown["tracking_data"])

        invalid_request = self.route("trend_track", "update", 1)
        self.assertIn("error", invalid_request["tracking_data"])

        with patch.object(
            self.toolbox,
            "trend_track",
            side_effect=RuntimeError("programming failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "programming failure"):
                self.toolbox.tool_to_route(
                    "trend_track",
                    "get",
                    1,
                )

    def test_crime_rate_regression_sequence(self):
        result = None
        for DP_assignment, crime_rate in enumerate(
            [10, 15, 14, 13, 12],
            start=1,
        ):
            result = self.set_trend(
                DP_assignment,
                {"crime_rate": crime_rate},
            )

        self.assertIsNotNone(result)
        self.assertEqual(
            result["tracking_data"],
            {
                "long_horizon": {
                    "beginning_decision_point": "DP1_1",
                    "last_decision_point": "DP5_1",
                    "values": {"crime_rate": "increased"},
                },
                "mid_horizon": {
                    "beginning_decision_point": "DP3_1",
                    "last_decision_point": "DP5_1",
                    "values": {"crime_rate": "decreased"},
                },
                "short_horizon": {
                    "beginning_decision_point": "DP4_1",
                    "last_decision_point": "DP5_1",
                    "values": {"crime_rate": "decreased"},
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
