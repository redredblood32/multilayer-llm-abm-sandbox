from __future__ import annotations

from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import pytest

from reflection_engine.Reflection_engine_UI.components import cohort_semantic_plots as plots
from reflection_engine.Reflection_engine_UI.components.measurement_view import (
    MeasurementViewIndex,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "reflection_engine" / "Reflection_engine_UI"
def _semantic_fixture() -> tuple[dict[str, Any], dict[str, Any], MeasurementViewIndex]:
    observations = [
        {
            "observation_id": observation_id,
            "agent_type_id": agent_type_id,
            "agent_id": f"agent-{observation_id}",
            "context": {"decision_point": decision_point, "tick": decision_point},
            "realised_action": {
                "action_space_id": action_space_id,
                "key": action_key,
                "label": action_label,
            },
        }
        for (
            observation_id,
            agent_type_id,
            decision_point,
            action_space_id,
            action_key,
            action_label,
        ) in (
            ("OBS-1", "AT-1", 1, "AS-1", "EVACUATE_NOW", "Evacuate now"),
            ("OBS-2", "AT-1", 2, "AS-1", "STAY", "Stay and defend"),
            ("OBS-3", "AT-1", 3, "AS-2", "PREPARE", "Prepare supplies"),
            ("OBS-4", "AT-1", 4, "AS-2", "WAIT", "Wait for advice"),
            ("OBS-5", "AT-2", 5, "AS-3", "SHARE", "Share information"),
        )
    ]
    categories = [
        {
            "agent_type_id": "AT-1",
            "highlevel_id": "H-ALWAYS",
            "highlevel_label": "Always present",
        },
        {
            "agent_type_id": "AT-1",
            "highlevel_id": "H-RISK",
            "highlevel_label": "Risk perception",
        },
        {
            "agent_type_id": "AT-1",
            "highlevel_id": "H-TRUST",
            "highlevel_label": "Trust",
        },
        {
            "agent_type_id": "AT-1",
            "highlevel_id": "H-READY",
            "highlevel_label": "Readiness",
        },
        {
            "agent_type_id": "AT-2",
            "highlevel_id": "H-OTHER",
            "highlevel_label": "Other type category",
        },
    ]
    present = {
        "OBS-1": {"H-ALWAYS", "H-RISK", "H-TRUST"},
        "OBS-2": {"H-ALWAYS", "H-RISK", "H-READY"},
        "OBS-3": {"H-ALWAYS", "H-RISK", "H-TRUST", "H-READY"},
        "OBS-4": {"H-ALWAYS", "H-TRUST"},
        "OBS-5": {"H-OTHER"},
    }
    category_presence = []
    for observation in observations:
        observation_id = observation["observation_id"]
        agent_type_id = observation["agent_type_id"]
        for category in categories:
            if category["agent_type_id"] != agent_type_id:
                continue
            category_presence.append(
                {
                    "observation_id": observation_id,
                    "agent_type_id": agent_type_id,
                    "highlevel_id": category["highlevel_id"],
                    "category_present": category["highlevel_id"] in present[observation_id],
                }
            )

    mapping_specs = [
        ("OBS-1", "S-1", "H-RISK", "positive"),
        ("OBS-1", "S-1", "H-RISK", "positive"),  # duplicate row
        ("OBS-1", "S-1", "H-TRUST", "positive"),  # multi-category signal
        ("OBS-2", "S-2", "H-RISK", "negative"),
        ("OBS-2", "S-3", "H-READY", "mixed"),
        ("OBS-3", "S-4", "H-RISK", "mixed"),
        ("OBS-3", "S-5", "H-TRUST", "negative"),
        ("OBS-3", "S-6", "H-READY", "positive"),
        ("OBS-4", "S-7", "H-TRUST", "mixed"),
        ("OBS-5", "S-8", "H-OTHER", "positive"),
    ]
    mappings = [
        {
            "observation_id": observation_id,
            "agent_type_id": "AT-2" if observation_id == "OBS-5" else "AT-1",
            "signal_id": signal_id,
            "highlevel_id": category_id,
            "direction": direction,
        }
        for observation_id, signal_id, category_id, direction in mapping_specs
    ]
    measurement = {
        "measurement_sha256": "measurement-semantic-plot-test",
        "identity_catalogues": {
            "action_space_catalog": {
                "AS-1": {
                    "options": [
                        {
                            "key": "EVACUATE_NOW_FOR_SAFETY",
                            "label": "Evacuate immediately for safety",
                        },
                        {"key": "STAY", "label": "Stay and defend"},
                    ]
                },
                "AS-2": {
                    "options": [
                        {"key": "PREPARE", "label": "Prepare supplies"},
                        {"key": "WAIT", "label": "Wait for advice"},
                    ]
                },
                "AS-3": {
                    "options": [
                        {"key": "SHARE", "label": "Share information"},
                    ]
                },
            }
        },
        "observations": observations,
        "tables": {
            "high_level_category_table": categories,
            "category_presence_table": category_presence,
            "low_to_high_mapping_table": mappings,
            "observation_profile_table": [
                {
                    "observation_id": row["observation_id"],
                    "profile_status": "frozen",
                }
                for row in observations
            ],
            "low_level_signal_table": [],
            "source_span_table": [],
            "signal_occurrence_table": [],
        },
        "provenance": {},
    }
    result = {
        "cohort_results": {
            "AT-1": {
                "cohort_catalog": {
                    "COH-A": {"observation_ids": ["OBS-1", "OBS-2", "OBS-3"]},
                    "COH-B": {"observation_ids": ["OBS-3", "OBS-4"]},
                },
                "action_distributions": [],
            },
            "AT-2": {
                "cohort_catalog": {
                    "COH-X": {"observation_ids": ["OBS-5"]},
                },
                "action_distributions": [],
            },
        }
    }
    return measurement, result, MeasurementViewIndex.build(measurement, result=result)


def _projection() -> plots.CohortSemanticProjection:
    measurement, _result, index = _semantic_fixture()
    return plots.build_cohort_semantic_projection(
        measurement,
        ["COH-B", "COH-A", "COH-A"],
        agent_type_id="AT-1",
        index=index,
    )


def test_direction_entropy_has_expected_bounds() -> None:
    assert plots.direction_entropy((7, 0, 0)) == 0.0
    assert plots.direction_entropy((1, 1, 1)) == pytest.approx(math.log2(3))
    with pytest.raises(plots.CohortSemanticPlotError):
        plots.direction_entropy((1, -1, 1))


def test_projection_pools_unique_whole_cohort_observations_within_agent_type() -> None:
    projection = _projection()

    assert projection.cohort_ids == ("COH-A", "COH-B")
    assert projection.observation_ids == ("OBS-1", "OBS-2", "OBS-3", "OBS-4")
    assert projection.observation_count == 4
    assert projection.cohort_count == 2

    measurement, _result, index = _semantic_fixture()
    with pytest.raises(plots.CohortSemanticPlotError, match="Agent-type"):
        plots.build_cohort_semantic_projection(
            measurement,
            ["COH-X"],
            agent_type_id="AT-1",
            index=index,
        )


def test_projection_uses_action_space_denominators_and_mapping_semantics() -> None:
    projection = _projection()
    categories = {row.highlevel_id: row for row in projection.categories}

    assert [row.highlevel_id for row in projection.categories] == [
        "H-ALWAYS",
        "H-RISK",
        "H-TRUST",
        "H-READY",
    ]
    assert [row.observation_count for row in projection.action_spaces] == [2, 2]
    assert categories["H-RISK"].prevalence_by_action_space == (100.0, 50.0)
    assert categories["H-TRUST"].prevalence_by_action_space == (50.0, 100.0)
    assert categories["H-RISK"].direction_counts == (1, 1, 1)
    assert categories["H-TRUST"].direction_counts == (1, 1, 1)
    assert categories["H-RISK"].signal_count == 3
    assert categories["H-RISK"].direction_entropy == pytest.approx(math.log2(3))
    assert "<br>" in projection.action_spaces[0].axis_label
    assert "Evacuate immediately for safety" in projection.action_spaces[0].hover_label


def test_conflicting_duplicate_mapping_is_rejected_deterministically() -> None:
    measurement, result, _index = _semantic_fixture()
    measurement["tables"]["low_to_high_mapping_table"].append(
        {
            "observation_id": "OBS-1",
            "agent_type_id": "AT-1",
            "signal_id": "S-1",
            "highlevel_id": "H-RISK",
            "direction": "negative",
        }
    )
    index = MeasurementViewIndex.build(measurement, result=result)

    with pytest.raises(
        plots.CohortSemanticPlotError, match="conflicting directions"
    ):
        plots.build_cohort_semantic_projection(
            measurement,
            ["COH-A"],
            agent_type_id="AT-1",
            index=index,
        )


def test_phi_is_symmetric_and_marks_constant_categories_undefined() -> None:
    projection = _projection()
    positions = {
        category.highlevel_id: index
        for index, category in enumerate(projection.categories)
    }
    risk = positions["H-RISK"]
    trust = positions["H-TRUST"]
    always = positions["H-ALWAYS"]

    assert projection.phi_matrix[risk][risk] == pytest.approx(1.0)
    assert projection.phi_matrix[risk][trust] == pytest.approx(-1 / 3)
    assert projection.phi_matrix[risk][trust] == projection.phi_matrix[trust][risk]
    assert all(value is None for value in projection.phi_matrix[always])
    assert all(row[always] is None for row in projection.phi_matrix)


def test_projection_and_figures_are_invariant_to_source_row_order() -> None:
    measurement, result, index = _semantic_fixture()
    original = plots.build_cohort_semantic_projection(
        measurement,
        ["COH-A", "COH-B"],
        agent_type_id="AT-1",
        index=index,
    )
    reordered_measurement = deepcopy(measurement)
    reordered_measurement["observations"].reverse()
    for rows in reordered_measurement["tables"].values():
        rows.reverse()
    reordered_result = deepcopy(result)
    reordered_result["cohort_results"]["AT-1"]["cohort_catalog"]["COH-A"][
        "observation_ids"
    ].reverse()
    reordered_index = MeasurementViewIndex.build(
        reordered_measurement, result=reordered_result
    )
    reordered = plots.build_cohort_semantic_projection(
        reordered_measurement,
        ["COH-B", "COH-A"],
        agent_type_id="AT-1",
        index=reordered_index,
    )

    assert reordered == original
    highlighted = plots.default_highlight_category(original)
    assert highlighted == "H-RISK"
    assert plots.build_prevalence_figure(
        reordered, highlighted
    ).to_plotly_json() == plots.build_prevalence_figure(
        original, highlighted
    ).to_plotly_json()


def test_figures_share_order_highlight_and_sparse_data_contracts() -> None:
    projection = _projection()
    highlighted = plots.default_highlight_category(projection)
    prevalence = plots.build_prevalence_figure(projection, highlighted)
    direction = plots.build_direction_figure(projection, highlighted)
    cooccurrence = plots.build_cooccurrence_figure(projection, highlighted)
    footprint = plots.build_footprint_figure(projection, highlighted)

    expected_labels = tuple(category.label for category in projection.categories)
    assert prevalence.layout.yaxis.ticktext == expected_labels
    assert direction.layout.yaxis.ticktext == expected_labels
    assert cooccurrence.layout.yaxis.ticktext == expected_labels
    assert len(prevalence.layout.shapes) == 1
    assert len(direction.layout.shapes) == 1
    assert len(cooccurrence.layout.shapes) == 2
    assert [trace.name for trace in direction.data] == [
        "Positive",
        "Negative",
        "Mixed",
    ]
    assert [trace.marker.color for trace in direction.data] == [
        plots.BLUE,
        plots.ORANGE,
        plots.GREEN,
    ]
    assert any("N/A" in row for row in cooccurrence.data[0].text)
    assert footprint.data[-1].marker.color == plots.TEAL

    categories = tuple(
        plots.CategoryProjection(
            **{
                **category.__dict__,
                "signal_count": 0,
                "positive_count": 0,
                "negative_count": 0,
                "mixed_count": 0,
                "direction_entropy": 0.0,
            }
        )
        for category in projection.categories
    )
    sparse = plots.CohortSemanticProjection(
        agent_type_id=projection.agent_type_id,
        cohort_ids=projection.cohort_ids,
        observation_ids=projection.observation_ids,
        action_spaces=projection.action_spaces,
        categories=categories,
        phi_matrix=tuple(
            tuple(None for _ in categories) for _ in categories
        ),
    )
    direction_sparse = plots.build_direction_figure(sparse, highlighted)
    cooccurrence_sparse = plots.build_cooccurrence_figure(sparse, highlighted)
    footprint_sparse = plots.build_footprint_figure(sparse, highlighted)
    assert direction_sparse.layout.annotations[0].text == (
        "No mapped signal data for these cohorts"
    )
    assert cooccurrence_sparse.layout.annotations[0].text == (
        "Not enough category variation"
    )
    assert footprint_sparse.layout.annotations[0].text == (
        "No mapped signal data for these cohorts"
    )
