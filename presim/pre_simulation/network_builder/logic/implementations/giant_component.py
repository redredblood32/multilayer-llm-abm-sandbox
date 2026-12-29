from __future__ import annotations

from typing import Any

import networkx as nx

from pre_simulation.network_builder.logic.logic_runtime_common import (
    ThresholdMetricRuntime,
    build_threshold_param_schema,
    largest_connected_component,
)


class GiantComponentRuntime(ThresholdMetricRuntime):
    module_id = "giant_component"
    display_name = "Giant Component"

    def _compute_value(
        self,
        graph: nx.Graph,
        _snapshot: Any,
    ) -> tuple[float, dict[str, Any]]:
        node_count = int(graph.number_of_nodes())
        edge_count = int(graph.number_of_edges())
        component = largest_connected_component(graph)
        component_node_count = int(component.number_of_nodes())
        if node_count <= 0:
            return 0.0, {
                "node_count": 0,
                "edge_count": edge_count,
                "largest_component_size": component_node_count,
            }
        value = component_node_count / node_count
        return value, {
            "node_count": node_count,
            "edge_count": edge_count,
            "largest_component_size": component_node_count,
        }


def _build_runtime(params: dict[str, Any]) -> GiantComponentRuntime:
    return GiantComponentRuntime(params)


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "giant_component",
        "display_name": "Giant Component",
        "glyph": "GC",
        "description": "Stops movement when the largest connected component covers the chosen share of nodes.",
        "category": "metric+termination",
        "supported_topologies": ("isolated", "bipartite"),
        "parameter_schema": build_threshold_param_schema(
            0.8,
            max_value=1.0,
            help_text="Largest connected-component size divided by total node count.",
        ),
        "build_runtime": _build_runtime,
    }
