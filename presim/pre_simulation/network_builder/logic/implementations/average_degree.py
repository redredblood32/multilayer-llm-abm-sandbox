from __future__ import annotations

from typing import Any

import networkx as nx

from pre_simulation.network_builder.logic.logic_runtime_common import (
    ThresholdMetricRuntime,
    build_threshold_param_schema,
)


class AverageDegreeRuntime(ThresholdMetricRuntime):
    module_id = "average_degree"
    display_name = "Average Degree"

    def _compute_value(
        self,
        graph: nx.Graph,
        _snapshot: Any,
    ) -> tuple[float, dict[str, Any]]:
        node_count = int(graph.number_of_nodes())
        edge_count = int(graph.number_of_edges())
        if node_count <= 0:
            return 0.0, {
                "node_count": 0,
                "edge_count": edge_count,
            }
        total_degree = float(sum(dict(graph.degree()).values()))
        value = total_degree / node_count
        return value, {
            "node_count": node_count,
            "edge_count": edge_count,
        }


def _build_runtime(params: dict[str, Any]) -> AverageDegreeRuntime:
    return AverageDegreeRuntime(params)


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "average_degree",
        "display_name": "Average Degree",
        "glyph": "AD",
        "description": "Stops movement when the graph's mean node degree crosses the chosen threshold.",
        "category": "metric+termination",
        "supported_topologies": ("isolated", "bipartite"),
        "parameter_schema": build_threshold_param_schema(
            1.0,
            help_text="Mean degree across all nodes in the meeting graph.",
        ),
        "build_runtime": _build_runtime,
    }
