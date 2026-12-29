from __future__ import annotations

from typing import Any

import networkx as nx

from pre_simulation.network_builder.logic.logic_runtime_common import (
    ThresholdMetricRuntime,
    build_threshold_param_schema,
    largest_connected_component,
)


class AveragePathLengthRuntime(ThresholdMetricRuntime):
    module_id = "average_path_length"
    display_name = "Average Path Length"

    def _compute_value(
        self,
        graph: nx.Graph,
        _snapshot: Any,
    ) -> tuple[float, dict[str, Any]]:
        node_count = int(graph.number_of_nodes())
        edge_count = int(graph.number_of_edges())
        component = largest_connected_component(graph)
        component_node_count = int(component.number_of_nodes())
        component_edge_count = int(component.number_of_edges())
        if component_node_count <= 1:
            return 0.0, {
                "node_count": node_count,
                "edge_count": edge_count,
                "largest_component_size": component_node_count,
                "largest_component_edge_count": component_edge_count,
            }
        value = float(nx.average_shortest_path_length(component))
        return value, {
            "node_count": node_count,
            "edge_count": edge_count,
            "largest_component_size": component_node_count,
            "largest_component_edge_count": component_edge_count,
        }


def _build_runtime(params: dict[str, Any]) -> AveragePathLengthRuntime:
    return AveragePathLengthRuntime(params)


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "average_path_length",
        "display_name": "Average Path Length",
        "glyph": "APL",
        "description": "Stops movement when the largest connected component's mean shortest-path length crosses the threshold.",
        "category": "metric+termination",
        "supported_topologies": ("isolated", "bipartite"),
        "parameter_schema": build_threshold_param_schema(
            2.0,
            help_text="Average shortest-path length on the largest connected component.",
        ),
        "build_runtime": _build_runtime,
    }
