from __future__ import annotations

from typing import Any

from pre_simulation.network_builder.logic.logic_registry import LogicResult


class DensityRuntime:
    def __init__(self, params: dict[str, Any]) -> None:
        raw_ideal_density = dict(params or {}).get("ideal_density", 0.3)
        self.params = {
            "ideal_density": 0.3 if raw_ideal_density is None else float(raw_ideal_density),
        }
        self._last_value: float = 0.0
        self._last_capacity: int = 0
        self._last_pairs: int = 0
        self._last_step_index: int = 0

    def compute(self, snapshot) -> LogicResult:
        reachable_pair_capacity = int(getattr(snapshot, "reachable_pair_capacity", 0) or 0)
        met_pair_count = int(getattr(snapshot, "met_pair_count", 0) or 0)
        value = (
            met_pair_count / reachable_pair_capacity
            if reachable_pair_capacity > 0
            else 0.0
        )
        self._last_value = float(value)
        self._last_capacity = reachable_pair_capacity
        self._last_pairs = met_pair_count
        self._last_step_index = int(getattr(snapshot, "step_index", 0) or 0)
        return LogicResult(
            module_id="density",
            value=float(value),
            label="Meeting Density",
            details={
                "ideal_density": float(self.params["ideal_density"]),
                "met_pair_count": met_pair_count,
                "reachable_pair_capacity": reachable_pair_capacity,
                "step_index": self._last_step_index,
                "topology": str(getattr(snapshot, "topology", "")),
            },
        )

    def check_termination(self, snapshot) -> bool:
        result = self.compute(snapshot)
        return float(result.value) >= float(self.params["ideal_density"])

    def export_status(self) -> dict[str, Any]:
        return {
            "module_id": "density",
            "display_name": "Meeting Density",
            "value": float(self._last_value),
            "target": float(self.params["ideal_density"]),
            "comparison": ">=",
            "met_pair_count": int(self._last_pairs),
            "reachable_pair_capacity": int(self._last_capacity),
            "step_index": int(self._last_step_index),
            "satisfied": bool(self._last_value >= float(self.params["ideal_density"])),
        }


def _build_runtime(params: dict[str, Any]) -> DensityRuntime:
    return DensityRuntime(params)


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "density",
        "display_name": "Meeting Density",
        "glyph": "D",
        "description": "Stops movement once the observed meeting density reaches a target threshold.",
        "category": "metric+termination",
        "supported_topologies": ("isolated", "bipartite"),
        "parameter_schema": [
            {
                "key": "ideal_density",
                "label": "Target Density",
                "kind": "float",
                "default": 0.3,
                "min_value": 0.05,
                "max_value": 1.0,
                "step": 0.05,
                "help_text": "Stop once met pairs divided by reachable pairs reaches this value.",
            }
        ],
        "build_runtime": _build_runtime,
    }
