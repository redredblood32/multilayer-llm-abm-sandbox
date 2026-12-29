from __future__ import annotations

import unittest

from pre_simulation.profile_builder.storage.final_result_quality_testing_module import (
    STAGE1_MMR_COMPARISON_FIELDS,
    STAGE1_TARGET_FIT_FIELDS,
    build_stage1_mmr_comparison_rows,
    build_stage1_target_fit_rows,
)


def _marginals(age_young: float, urban: float) -> list[dict[str, object]]:
    return [
        {
            "variable": "age",
            "value": "young",
            "target_proportion": 0.6,
            "realised_proportion": age_young,
        },
        {
            "variable": "age",
            "value": "older",
            "target_proportion": 0.4,
            "realised_proportion": 1.0 - age_young,
        },
        {
            "variable": "region",
            "value": "urban",
            "target_proportion": 0.5,
            "realised_proportion": urban,
        },
        {
            "variable": "region",
            "value": "regional",
            "target_proportion": 0.5,
            "realised_proportion": 1.0 - urban,
        },
    ]


class ProfileBuilderFitTableTests(unittest.TestCase):
    def test_stage1_rows_preserve_order_and_repeat_variable_tvd(self) -> None:
        rows = build_stage1_target_fit_rows(
            "Researchers", _marginals(0.55, 0.7)
        )
        self.assertEqual(tuple(rows[0]), STAGE1_TARGET_FIT_FIELDS)
        self.assertEqual(
            [(row["var_name"], row["value"]) for row in rows],
            [
                ("age", "young"),
                ("age", "older"),
                ("region", "urban"),
                ("region", "regional"),
            ],
        )
        self.assertEqual(rows[0]["stage_1_tvd"], 0.05)
        self.assertEqual(rows[1]["stage_1_tvd"], 0.05)
        self.assertEqual(rows[2]["stage_1_tvd"], 0.2)
        self.assertTrue(all(row["agent_type"] == "Researchers" for row in rows))

    def test_mmr_rows_calculate_target_relative_improvement(self) -> None:
        stage1 = _marginals(0.55, 0.7)
        stage2 = _marginals(0.59, 0.75)
        rows = build_stage1_mmr_comparison_rows(
            "Researchers", stage1, stage2
        )
        self.assertEqual(tuple(rows[0]), STAGE1_MMR_COMPARISON_FIELDS)
        self.assertAlmostEqual(rows[0]["improvement"], 0.04)
        self.assertAlmostEqual(rows[2]["improvement"], -0.05)
        self.assertAlmostEqual(rows[0]["stage_1_tvd"], 0.05)
        self.assertAlmostEqual(rows[0]["stage_2_tvd"], 0.01)
        self.assertAlmostEqual(rows[2]["stage_1_tvd"], 0.2)
        self.assertAlmostEqual(rows[2]["stage_2_tvd"], 0.25)

    def test_zero_improvement_is_retained(self) -> None:
        stage1 = _marginals(0.55, 0.7)
        rows = build_stage1_mmr_comparison_rows(
            "Researchers", stage1, stage1
        )
        self.assertTrue(all(row["improvement"] == 0.0 for row in rows))

    def test_mmr_requires_matching_keys_and_targets(self) -> None:
        stage1 = _marginals(0.55, 0.7)
        missing = _marginals(0.59, 0.75)[:-1]
        with self.assertRaisesRegex(ValueError, "keys do not match"):
            build_stage1_mmr_comparison_rows("Researchers", stage1, missing)

        changed_target = _marginals(0.59, 0.75)
        changed_target[0]["target_proportion"] = 0.5
        with self.assertRaisesRegex(ValueError, "targets do not match"):
            build_stage1_mmr_comparison_rows(
                "Researchers", stage1, changed_target
            )

    def test_proportion_values_must_remain_numeric_and_bounded(self) -> None:
        invalid = _marginals(0.55, 0.7)
        invalid[0]["realised_proportion"] = 1.01
        with self.assertRaisesRegex(ValueError, r"must be in \[0, 1\]"):
            build_stage1_target_fit_rows("Researchers", invalid)


if __name__ == "__main__":
    unittest.main()
