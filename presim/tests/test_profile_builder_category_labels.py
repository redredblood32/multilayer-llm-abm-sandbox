from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.profile_builder.agents.agent import _parse_rule
from pre_simulation.profile_builder.agents.builder_payload import (
    parse_builder_numeric_spec,
    validate_builder_profile_value,
)
from pre_simulation.profile_builder.domain.category_labels import (
    canonical_category_label,
    resolve_category_label,
)
from pre_simulation.profile_builder.domain.pruning_rule_validation import (
    parse_predefined_pruning_rules,
)
from pre_simulation.profile_builder.storage.digestor import _parse_values


def _config(**domains: tuple[str, ...]) -> SimpleNamespace:
    return SimpleNamespace(
        population=SimpleNamespace(
            variables=[
                SimpleNamespace(
                    variable=name,
                    values=[SimpleNamespace(value=value) for value in values],
                )
                for name, values in domains.items()
            ]
        )
    )


class CategoryLabelHelperTests(unittest.TestCase):
    def test_canonical_label_ignores_spacing_dash_style_and_case(self) -> None:
        self.assertEqual(canonical_category_label(" 65 + "), "65+")
        self.assertEqual(canonical_category_label("13 – 54"), "13-54")
        self.assertEqual(canonical_category_label("High  School"), "highschool")

    def test_resolve_prefers_exact_and_rejects_ambiguous_matches(self) -> None:
        self.assertEqual(resolve_category_label("65+", ["18-64", "65 +"]), "65 +")
        self.assertEqual(resolve_category_label("65 +", ["65 +", "65+"]), "65 +")
        self.assertIsNone(resolve_category_label("65  +", ["65 +", "65+"]))
        self.assertIsNone(resolve_category_label("70+", ["65+"]))


class BuilderValueValidationTests(unittest.TestCase):
    def test_spaced_and_en_dash_labels_are_range_checked(self) -> None:
        self.assertIsNotNone(parse_builder_numeric_spec("65 +"))
        self.assertIsNotNone(parse_builder_numeric_spec("13 – 54"))
        self.assertEqual(validate_builder_profile_value("age", 70, "65 +"), 70)
        with self.assertRaises(ValueError):
            validate_builder_profile_value("age", 12, "13 - 54")

    def test_integer_strings_are_coerced(self) -> None:
        self.assertEqual(validate_builder_profile_value("age", "70", "65+"), 70)
        self.assertEqual(validate_builder_profile_value("age", " 30 ", "13-54"), 30)
        self.assertEqual(validate_builder_profile_value("age", "30.0", "13-54"), 30)
        with self.assertRaises(ValueError):
            validate_builder_profile_value("age", "60", "65+")
        with self.assertRaises(ValueError):
            validate_builder_profile_value("age", "30.5", "13-54")
        with self.assertRaises(ValueError):
            validate_builder_profile_value("age", True, "13-54")

    def test_echoed_label_variants_are_accepted(self) -> None:
        self.assertEqual(validate_builder_profile_value("age", "65 +", "65+"), 65)
        self.assertEqual(validate_builder_profile_value("age", "13-54", "13-54"), "13-54")
        self.assertEqual(validate_builder_profile_value("age", "13 - 54", "13-54"), "13-54")
        with self.assertRaises(ValueError):
            validate_builder_profile_value("age", "65+ years", "65+")

    def test_non_band_labels_are_unchanged(self) -> None:
        self.assertEqual(validate_builder_profile_value("job", "nurse", "Health"), "nurse")
        self.assertEqual(validate_builder_profile_value("age", "x", "13-54s"), "x")


class RuleLabelMatchingTests(unittest.TestCase):
    def test_live_rule_stores_the_configured_label(self) -> None:
        config = _config(age=("18-64", "65 +"), car=("yes", "no"))
        rule = _parse_rule(
            {"assignments": [
                {"variable": "age", "value": "65+"},
                {"variable": "car", "value": "Yes"},
            ]},
            ("65 +", "yes"),
            config,
        )
        self.assertEqual(rule.assignments, (("age", "65 +"), ("car", "yes")))

    def test_live_rule_still_rejects_a_different_value(self) -> None:
        config = _config(age=("18-64", "65 +"), car=("yes", "no"))
        with self.assertRaisesRegex(ValueError, "does not match sampled path value"):
            _parse_rule(
                {"assignments": [
                    {"variable": "age", "value": "18-64"},
                    {"variable": "car", "value": "yes"},
                ]},
                ("65 +", "yes"),
                config,
            )

    def test_predefined_rule_stores_the_configured_label(self) -> None:
        config = _config(age=("13–54", "65 +"), car=("yes", "no"))
        rules = parse_predefined_pruning_rules(
            [{
                "assignments": [
                    {"variable": "age", "value": "13-54"},
                    {"variable": "car", "value": "no"},
                ],
                "reason": "test",
            }],
            config,
        )
        self.assertEqual(rules[0].assignments, (("age", "13–54"), ("car", "no")))

    def test_predefined_rule_rejects_unknown_value(self) -> None:
        config = _config(age=("13-54", "65 +"), car=("yes", "no"))
        with self.assertRaisesRegex(ValueError, "is not configured for"):
            parse_predefined_pruning_rules(
                [{
                    "assignments": [
                        {"variable": "age", "value": "70+"},
                        {"variable": "car", "value": "no"},
                    ],
                    "reason": "test",
                }],
                config,
            )


class DigestorDuplicateLabelTests(unittest.TestCase):
    def test_spacing_variants_are_duplicates(self) -> None:
        errors: list[str] = []
        _parse_values(
            variable_name="age",
            values_raw=[
                {"value": "65+", "proportion": 0.5},
                {"value": "65 +", "proportion": 0.5},
            ],
            context="population.variables[0].values",
            errors=errors,
        )
        self.assertTrue(any("Duplicate value name '65 +'" in error for error in errors))

    def test_distinct_labels_pass(self) -> None:
        errors: list[str] = []
        _parse_values(
            variable_name="age",
            values_raw=[
                {"value": "13-54", "proportion": 0.5},
                {"value": "65 +", "proportion": 0.5},
            ],
            context="population.variables[0].values",
            errors=errors,
        )
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
