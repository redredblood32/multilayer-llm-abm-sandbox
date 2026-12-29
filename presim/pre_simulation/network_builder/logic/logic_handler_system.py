from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def _load_logic_registry_module():
    module_path = Path(__file__).resolve().parent / "logic_registry.py"
    module_spec = importlib.util.spec_from_file_location(
        "network_engine_reimagined_logic_registry_module",
        module_path,
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Unable to load logic registry from {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


LOGIC_REGISTRY = _load_logic_registry_module()

def build_default_logic_config(target_density: float = 0.3) -> dict[str, Any]:
    return {
        "enabled_modules": [
            {
                "module_id": "density",
                "params": {
                    "ideal_density": float(target_density),
                },
            }
        ],
        "operators": [],
    }


def normalize_logic_config(
    logic_config: dict[str, Any] | None,
    *,
    topology: str,
    default_density: float = 0.3,
) -> dict[str, Any]:
    normalized_topology = str(topology).strip()
    if not normalized_topology:
        raise ValueError("Topology is required for logic normalization.")
    if logic_config is None:
        return build_default_logic_config(default_density)
    if not isinstance(logic_config, dict):
        raise ValueError("Logic config must be a dictionary or None.")

    raw_modules = list(logic_config.get("enabled_modules", []) or [])
    if len(raw_modules) != 1:
        raise ValueError("Logic config must contain exactly one enabled module.")

    raw_operators = list(logic_config.get("operators", []) or [])
    if raw_operators:
        raise ValueError("Logic operators are no longer supported.")

    raw_module = raw_modules[0]
    if not isinstance(raw_module, dict):
        raise ValueError("Enabled logic module entries must be dictionaries.")

    module_id = str(raw_module.get("module_id", "") or "").strip()
    if not module_id:
        raise ValueError("Logic module id is required.")

    module_spec = LOGIC_REGISTRY.get_logic_module_spec(module_id)
    if normalized_topology not in module_spec.supported_topologies:
        raise ValueError(
            f"Logic module '{module_id}' is not supported for topology '{normalized_topology}'."
        )

    normalized_params = LOGIC_REGISTRY.normalize_module_params(
        module_id,
        dict(raw_module.get("params", {}) or {}),
    )
    if module_id == "density":
        normalized_params["ideal_density"] = float(normalized_params["ideal_density"])

    return {
        "enabled_modules": [
            {
                "module_id": module_id,
                "params": normalized_params,
            }
        ],
        "operators": [],
    }


class LogicHandler:
    """Orchestrates one logic module runtime for one layer or order context."""

    def __init__(
        self,
        logic_config: dict[str, Any] | None,
        *,
        topology: str,
        default_density: float = 0.3,
    ):
        self.logic_config = normalize_logic_config(
            logic_config,
            topology=topology,
            default_density=default_density,
        )
        module_entry = dict(self.logic_config["enabled_modules"][0])
        self._module_id = str(module_entry["module_id"])
        self._runtime = LOGIC_REGISTRY.build_logic_runtime(
            self._module_id,
            dict(module_entry.get("params", {}) or {}),
        )

    def build_snapshot(
        self,
        *,
        topology: str,
        layer_agent_counts: dict[str, int],
        met_pair_count: int,
        reachable_pair_capacity: int,
        step_index: int,
        graph=None,
    ):
        return LOGIC_REGISTRY.LogicSnapshot(
            topology=str(topology),
            layer_agent_counts={str(key): int(value) for key, value in dict(layer_agent_counts).items()},
            met_pair_count=int(met_pair_count),
            reachable_pair_capacity=int(reachable_pair_capacity),
            step_index=int(step_index),
            graph=graph,
        )

    def compute(self, snapshot):
        return self._runtime.compute(snapshot)

    def should_terminate(self, snapshot) -> bool:
        return bool(self._runtime.check_termination(snapshot))

    def export_status(self) -> dict[str, Any]:
        return dict(self._runtime.export_status() or {})
