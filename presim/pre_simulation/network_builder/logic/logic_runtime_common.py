from __future__ import annotations

from typing import Any

import networkx as nx

from pre_simulation.network_builder.logic.logic_registry import LogicResult


def build_threshold_param_schema(
    default_target: float,
    *,
    min_value: float = 0.0,
    max_value: float | None = None,
    step: float = 0.05,
    help_text: str = "",
) -> list[dict[str, Any]]:
    target_spec: dict[str, Any] = {
        "key": "target_value",
        "label": "Target Value",
        "kind": "float",
        "default": float(default_target),
        "min_value": float(min_value),
        "step": float(step),
        "help_text": str(help_text),
    }
    if max_value is not None:
        target_spec["max_value"] = float(max_value)
    return [
        {
            "key": "comparison",
            "label": "Comparison",
            "kind": "select",
            "default": ">=",
            "options": (">=", "<="),
        },
        target_spec,
    ]


def compare_values(value: float, target: float, comparison: str) -> bool:
    normalized_comparison = str(comparison).strip()
    if normalized_comparison == ">=":
        return float(value) >= float(target)
    if normalized_comparison == "<=":
        return float(value) <= float(target)
    raise ValueError(f"Unsupported comparison '{comparison}'")


def coerce_graph(snapshot: Any) -> nx.Graph:
    graph = getattr(snapshot, "graph", None)
    if graph is None:
        return nx.Graph()
    if isinstance(graph, nx.Graph):
        return graph.copy()
    return nx.Graph(graph)


def largest_connected_component(graph: nx.Graph) -> nx.Graph:
    if graph.number_of_nodes() == 0:
        return graph.copy()
    component_nodes = max(nx.connected_components(graph), key=len)
    return graph.subgraph(component_nodes).copy()


class ThresholdMetricRuntime:
    module_id = ""
    display_name = ""

    def __init__(self, params: dict[str, Any]) -> None:
        raw_params = dict(params or {})
        comparison = str(raw_params.get("comparison", ">=")).strip()
        if comparison not in {">=", "<="}:
            raise ValueError(f"Unsupported comparison '{comparison}'")
        self.params = {
            "comparison": comparison,
            "target_value": float(raw_params.get("target_value", 0.0)),
        }
        self._last_value = 0.0
        self._last_satisfied = False
        self._last_details: dict[str, Any] = {}

    def _compute_value(self, graph: nx.Graph, snapshot: Any) -> tuple[float, dict[str, Any]]:
        raise NotImplementedError

    def compute(self, snapshot: Any) -> LogicResult:
        graph = coerce_graph(snapshot)
        value, details = self._compute_value(graph, snapshot)
        self._last_value = float(value)
        self._last_details = dict(details or {})
        self._last_satisfied = compare_values(
            self._last_value,
            float(self.params["target_value"]),
            str(self.params["comparison"]),
        )
        return LogicResult(
            module_id=str(self.module_id),
            value=float(self._last_value),
            label=str(self.display_name),
            details=dict(self._last_details),
        )

    def check_termination(self, snapshot: Any) -> bool:
        self.compute(snapshot)
        return bool(self._last_satisfied)

    def export_status(self) -> dict[str, Any]:
        return {
            "module_id": str(self.module_id),
            "display_name": str(self.display_name),
            "value": float(self._last_value),
            "target": float(self.params["target_value"]),
            "comparison": str(self.params["comparison"]),
            "satisfied": bool(self._last_satisfied),
            **dict(self._last_details),
        }
