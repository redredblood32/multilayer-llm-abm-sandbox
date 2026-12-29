from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_UI.components.consolidation_dendrogram import (
    ConsolidationDendrogramError,
    build_consolidation_dendrogram_figure,
    build_consolidation_dendrogram_outcome,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
def _inventory(identity: str, label: str, type_id: str = "AT-1") -> dict:
    return {
        "inventory_id": identity,
        "agent_type_id": type_id,
        "label": label,
        "support_count": 2,
        "observation_count": 2,
        "directions": ["positive"],
    }


def _node(
    identity: str,
    label: str,
    inventory_ids: list[str],
    source_node_ids: list[str],
    *,
    level: int,
    type_id: str = "AT-1",
) -> dict:
    return {
        "node_id": identity,
        "agent_type_id": type_id,
        "label": label,
        "definition": f"Definition for {label}",
        "support_count": len(inventory_ids) * 2,
        "inventory_ids": inventory_ids,
        "source_node_ids": source_node_ids,
        "level": level,
    }


def _category(
    identity: str,
    label: str,
    inventory_ids: list[str],
    source_node_ids: list[str],
    *,
    type_id: str = "AT-1",
) -> dict:
    return {
        "highlevel_id": identity,
        "agent_type_id": type_id,
        "highlevel_label": label,
        "definition": f"Final definition for {label}",
        "supporting_inventory_ids": inventory_ids,
        "source_node_ids": source_node_ids,
    }


def _measurement() -> dict:
    return {
        "tables": {
            "low_level_inventory_table": [
                _inventory("I-1", "Alpha"),
                _inventory("I-2", "A very long low-level label that must be abbreviated safely"),
                _inventory("I-3", "Gamma"),
                _inventory("I-X", "Other type", "AT-2"),
            ],
            "hierarchy_node_table": [
                _node("N-1", "Alpha group", ["I-1"], [], level=1),
                _node("N-2", "Beta group", ["I-2"], [], level=1),
                # Deliberately shares the stored level with its children. The
                # display must use topological depth so the branches remain visible.
                _node("N-3", "Category one", ["I-1", "I-2"], ["N-1", "N-2"], level=1),
                _node("N-4", "Category two", ["I-3"], [], level=1),
                _node("N-X", "Other root", ["I-X"], [], level=1, type_id="AT-2"),
            ],
            "high_level_category_table": [
                _category("C-1", "Category one", ["I-1", "I-2"], ["N-3"]),
                _category("C-2", "Category two", ["I-3"], ["N-4"]),
                _category("C-X", "Other root", ["I-X"], ["N-X"], type_id="AT-2"),
            ],
        }
    }


def test_builds_deterministic_agent_type_isolated_forest() -> None:
    measurement = _measurement()
    view = build_consolidation_dendrogram_figure(measurement, "AT-1")

    assert view.figure is not None
    assert view.leaf_count == 3
    assert view.category_count == 2
    assert view.warnings == ()
    assert [trace.name for trace in view.figure.data if trace.showlegend] == [
        "Category one",
        "Category two",
    ]
    assert view.figure.layout.yaxis.title.text == "Grouping stage"
    assert len(view.figure.layout.xaxis.tickvals) == view.leaf_count
    assert "rangeslider" not in view.figure.layout.xaxis.to_plotly_json()
    assert view.figure.layout.xaxis.fixedrange is False
    assert view.figure.layout.yaxis.fixedrange is False
    assert view.figure.layout.dragmode == "pan"
    assert max(
        y
        for trace in view.figure.data
        for y in trace.y
        if y is not None
    ) == 2.0
    assert "Other type" not in " ".join(view.figure.layout.xaxis.ticktext)
    assert any("…" in label for label in view.figure.layout.xaxis.ticktext)

    reversed_measurement = deepcopy(measurement)
    for rows in reversed_measurement["tables"].values():
        rows.reverse()
    rebuilt = build_consolidation_dendrogram_figure(reversed_measurement, "AT-1")
    assert rebuilt.figure is not None
    assert view.figure.to_json() == rebuilt.figure.to_json()


def test_single_leaf_category_and_json_round_trip_are_supported() -> None:
    measurement = _measurement()
    for table in measurement["tables"].values():
        table[:] = [row for row in table if row.get("agent_type_id") == "AT-1"]
    measurement["tables"]["low_level_inventory_table"] = [
        measurement["tables"]["low_level_inventory_table"][2]
    ]
    measurement["tables"]["hierarchy_node_table"] = [
        measurement["tables"]["hierarchy_node_table"][3]
    ]
    measurement["tables"]["high_level_category_table"] = [
        measurement["tables"]["high_level_category_table"][1]
    ]

    before = build_consolidation_dendrogram_figure(measurement, "AT-1")
    after = build_consolidation_dendrogram_figure(
        json.loads(json.dumps(measurement)), "AT-1"
    )
    assert before.figure is not None
    assert before.leaf_count == before.category_count == 1
    assert before.figure.to_json() == after.figure.to_json()


def test_large_tree_samples_axis_labels_but_keeps_every_leaf_hoverable() -> None:
    leaf_count = 600
    measurement = {
        "tables": {
            "low_level_inventory_table": [
                _inventory(f"I-{index:04d}", f"Label {index:04d}")
                for index in range(leaf_count)
            ],
            "low_level_signal_table": [
                {
                    "signal_id": f"S-{index:04d}",
                    "agent_type_id": "AT-1",
                    "observation_id": f"O-{index:04d}",
                    "low_level_label": f"Label {index:04d}",
                }
                for index in range(leaf_count)
            ],
            "inventory_membership_table": [
                {
                    "signal_id": f"S-{index:04d}",
                    "inventory_id": f"I-{index:04d}",
                    "agent_type_id": "AT-1",
                }
                for index in range(leaf_count)
            ],
            "hierarchy_node_table": [
                _node(
                    "N-ROOT",
                    "Large category",
                    [f"I-{index:04d}" for index in range(leaf_count)],
                    [],
                    level=1,
                )
            ],
            "high_level_category_table": [
                _category(
                    "C-ROOT",
                    "Large category",
                    [f"I-{index:04d}" for index in range(leaf_count)],
                    ["N-ROOT"],
                )
            ],
        }
    }

    view = build_consolidation_dendrogram_figure(measurement, "AT-1")
    assert view.figure is not None
    assert view.leaf_count == leaf_count
    assert list(view.figure.layout.xaxis.tickvals) == [
        float(round(slot * (leaf_count - 1) / 39)) for slot in range(40)
    ]
    assert len(view.figure.layout.xaxis.ticktext) == 40
    assert view.figure.layout.xaxis.tickvals[0] == 0.0
    assert view.figure.layout.xaxis.tickvals[-1] == float(leaf_count - 1)
    assert "rangeslider" not in view.figure.layout.xaxis.to_plotly_json()
    assert view.figure.layout.xaxis.fixedrange is False
    assert view.figure.layout.yaxis.fixedrange is False
    assert view.figure.layout.dragmode == "pan"
    hover_text = [
        text
        for trace in view.figure.data
        for text in (trace.text or [])
        if "Atomic signal" in text
    ]
    assert len(hover_text) == leaf_count
    assert len(view.figure.data) <= 3


def test_missing_lineage_returns_an_empty_view() -> None:
    view = build_consolidation_dendrogram_figure({"tables": {}}, "AT-1")
    assert view.figure is None
    assert "No complete" in view.warnings[0]


def test_incomplete_final_inventory_coverage_is_rejected() -> None:
    measurement = _measurement()
    measurement["tables"]["low_level_inventory_table"].append(
        _inventory("I-4", "Unlinked")
    )
    measurement["tables"]["low_level_inventory_table"].append(
        _inventory("I-5", "Residual")
    )
    measurement["tables"]["hierarchy_node_table"].append(
        _node("N-5", "Residual mapping unit", ["I-5"], [], level=1)
    )

    with pytest.raises(ConsolidationDendrogramError, match="cover inventory exactly once"):
        build_consolidation_dendrogram_figure(measurement, "AT-1")


def test_missing_and_cross_agent_references_are_rejected() -> None:
    missing = _measurement()
    missing["tables"]["hierarchy_node_table"][2]["source_node_ids"].append("N-MISSING")
    with pytest.raises(ConsolidationDendrogramError, match="missing hierarchy node"):
        build_consolidation_dendrogram_figure(missing, "AT-1")

    crossed = _measurement()
    crossed["tables"]["hierarchy_node_table"][2]["source_node_ids"].append("N-X")
    with pytest.raises(ConsolidationDendrogramError, match="another Agent type"):
        build_consolidation_dendrogram_figure(crossed, "AT-1")


def test_cycles_and_multiple_parents_are_rejected() -> None:
    cycle = _measurement()
    cycle["tables"]["hierarchy_node_table"][0]["source_node_ids"] = ["N-3"]
    cycle["tables"]["hierarchy_node_table"][0]["inventory_ids"] = ["I-1", "I-2"]
    with pytest.raises(ConsolidationDendrogramError, match="cycle|overlapping"):
        build_consolidation_dendrogram_figure(cycle, "AT-1")

    duplicate_parent = _measurement()
    duplicate_parent["tables"]["hierarchy_node_table"].append(
        _node("N-5", "Second parent", ["I-1"], ["N-1"], level=2)
    )
    with pytest.raises(ConsolidationDendrogramError, match="multiple parents"):
        build_consolidation_dendrogram_figure(duplicate_parent, "AT-1")


def test_hover_text_escapes_saved_labels() -> None:
    measurement = _measurement()
    measurement["tables"]["low_level_inventory_table"][0]["label"] = "<script>alert(1)</script>"
    view = build_consolidation_dendrogram_figure(measurement, "AT-1")
    rendered_hover = " ".join(
        text
        for trace in view.figure.data
        for text in (trace.text or [])
    )
    assert "<script>" not in rendered_hover
    assert "&lt;script&gt;" in rendered_hover


def test_mixed_node_renders_child_union_and_direct_remainder_once() -> None:
    inventory_ids = [f"I-{index}" for index in range(1, 7)]
    measurement = {
        "tables": {
            "low_level_inventory_table": [
                _inventory(item, f"Theme {item}") for item in inventory_ids
            ],
            "hierarchy_node_table": [
                _node("N-A", "Child A", ["I-1", "I-2"], [], level=1),
                _node("N-B", "Child B", ["I-3", "I-4"], [], level=1),
                _node(
                    "NODE-L01-0221FEB6B979930DB1AEFCE3",
                    "Institutional Response",
                    inventory_ids,
                    ["N-A", "N-B"],
                    level=2,
                ),
            ],
            "high_level_category_table": [
                _category(
                    "C-ROOT",
                    "Institutional Response",
                    inventory_ids,
                    ["NODE-L01-0221FEB6B979930DB1AEFCE3"],
                )
            ],
        }
    }

    view = build_consolidation_dendrogram_figure(measurement, "AT-1")
    assert view.figure is not None
    assert view.leaf_count == 6
    hover = " ".join(text for trace in view.figure.data for text in (trace.text or []))
    assert "Direct inputs: 4" in hover
    for item in inventory_ids:
        assert sum(item in text for trace in view.figure.data for text in (trace.text or [])) == 1


def test_operation_lineage_uses_atomic_leaves_rows_styles_and_authoritative_counts() -> None:
    inventories = [_inventory("I-1", "Alpha"), _inventory("I-2", "Beta")]
    signals = [
        {"signal_id": "S-1", "agent_type_id": "AT-1", "observation_id": "O-1", "low_level_label": "Alpha"},
        {"signal_id": "S-2", "agent_type_id": "AT-1", "observation_id": "O-2", "low_level_label": "Beta"},
    ]
    memberships = [
        {"signal_id": "S-1", "inventory_id": "I-1", "agent_type_id": "AT-1"},
        {"signal_id": "S-2", "inventory_id": "I-2", "agent_type_id": "AT-1"},
    ]

    def operation_node(identity, kind, status, level, source_nodes, source_signals):
        row = _node(identity, identity, ["I-1", "I-2"] if identity not in {"E-1", "E-2"} else (["I-1"] if identity == "E-1" else ["I-2"]), source_nodes, level=level)
        row.update({"operation_kind": kind, "operation_status": status, "pyramid_level": level, "pass_kind": "initial" if level == 1 else "final", "source_signal_ids": source_signals})
        return row

    nodes = [
        operation_node("E-1", "exact", "retained", 1, [], ["S-1"]),
        operation_node("E-2", "exact", "retained", 1, [], ["S-2"]),
        operation_node("Q-1", "semantic_embedding", "combined", 1, ["E-1", "E-2"], []),
        operation_node("L-1", "llm", "retained", 1, ["Q-1"], []),
        operation_node("E-3", "exact", "retained", 2, ["L-1"], []),
        operation_node("Q-2", "semantic_embedding", "retained", 2, ["E-3"], []),
        operation_node("L-2", "llm", "retained", 2, ["Q-2"], []),
    ]
    nodes[2].update({"semantic_threshold": .9, "semantic_minimum_similarity": .93})
    nodes[-1]["support_count"] = 137
    measurement = {"tables": {
        "low_level_inventory_table": inventories,
        "low_level_signal_table": signals,
        "inventory_membership_table": memberships,
        "hierarchy_node_table": nodes,
        "high_level_category_table": [_category("C-1", "Final category", ["I-1", "I-2"], ["L-2"])],
    }}

    view = build_consolidation_dendrogram_figure(measurement, "AT-1")
    assert view.figure is not None and view.leaf_count == 2
    assert view.figure.layout.yaxis.title.text == "Operation row"
    assert {colour for trace in view.figure.data if trace.mode == "lines" for colour in [trace.line.color]} == {
        "rgba(46,145,229,0.35)", "rgba(46,145,229,0.65)", "rgba(46,145,229,1.00)"
    }
    marker_trace = next(trace for trace in view.figure.data if trace.mode == "markers")
    assert set(marker_trace.y) == {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0}
    assert "circle-open" in set(marker_trace.marker.symbol)
    hover = " ".join(marker_trace.text)
    assert "Detailed themes: 2" in hover
    assert "Signal occurrences: 137" in hover
    assert "Responses: 2" in hover
    assert hover.count("Complete-link minimum similarity") == 1


def test_safe_outcome_caches_a_structured_validation_failure_value() -> None:
    broken = _measurement()
    broken["tables"]["hierarchy_node_table"][2]["inventory_ids"] = ["I-1"]
    outcome = build_consolidation_dendrogram_outcome(broken, "AT-1")
    assert outcome.figure is None
    assert outcome.error_code == "lineage_validation_failed"
    assert outcome.diagnostic


def test_export_wires_current_lineage_renderer_and_saved_positions() -> None:
    charts = PROJECT_ROOT / "reflection_engine" / "Reflection_engine_main" / "result_export_charts.py"
    source = charts.read_text(encoding="utf-8")
    assert "build_consolidation_dendrogram_outcome(measurement, type_id)" in source
    assert "for raw in lineage.nodes" in source
    assert "for raw in lineage.edges" in source
    assert "Saved x coordinate" in source
    assert "Saved y coordinate" in source
