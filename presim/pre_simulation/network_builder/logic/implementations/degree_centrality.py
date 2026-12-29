from __future__ import annotations

from typing import Any

import networkx as nx

from pre_simulation.network_builder.logic.logic_runtime_common import (
    ThresholdMetricRuntime,
    build_threshold_param_schema,
)


class DegreeCentralityRuntime(ThresholdMetricRuntime):
    module_id = "degree_centrality"
    display_name = "Degree Centrality"

    def _compute_value(
        self,
        graph: nx.Graph,
        _snapshot: Any,
    ) -> tuple[float, dict[str, Any]]:
        node_count = int(graph.number_of_nodes())
        edge_count = int(graph.number_of_edges())
        if node_count <= 1:
            return 0.0, {
                "node_count": node_count,
                "edge_count": edge_count,
            }
        centrality = nx.degree_centrality(graph)
        value = max((float(score) for score in centrality.values()), default=0.0)
        return value, {
            "node_count": node_count,
            "edge_count": edge_count,
        }


def _build_runtime(params: dict[str, Any]) -> DegreeCentralityRuntime:
    return DegreeCentralityRuntime(params)


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "degree_centrality",
        "display_name": "Degree Centrality",
        "glyph": "DC",
        "description": "Stops movement when the maximum node degree centrality crosses the threshold.",
        "category": "metric+termination",
        "supported_topologies": ("isolated", "bipartite"),
        "parameter_schema": build_threshold_param_schema(
            0.25,
            max_value=1.0,
            help_text="Highest degree centrality among all nodes in the meeting graph.",
        ),
        "build_runtime": _build_runtime,
    }
