from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import networkx as nx


sys.modules.setdefault("logic_registry", sys.modules[__name__])
sys.modules.setdefault(
    "pre_simulation.network_builder.logic.logic_registry",
    sys.modules[__name__],
)


@dataclass(frozen=True)
class LogicParamSpec:
    key: str
    label: str
    kind: str
    default: Any
    min_value: int | float | None = None
    max_value: int | float | None = None
    step: int | float | None = None
    help_text: str = ""
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class LogicModuleSpec:
    module_id: str
    display_name: str
    glyph: str
    description: str
    category: str
    supported_topologies: tuple[str, ...]
    parameter_schema: tuple[LogicParamSpec, ...]
    build_runtime: Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class LogicSnapshot:
    topology: str
    layer_agent_counts: dict[str, int]
    met_pair_count: int
    reachable_pair_capacity: int
    step_index: int
    graph: nx.Graph | None = None


@dataclass(frozen=True)
class LogicResult:
    module_id: str
    value: float
    label: str
    details: dict[str, Any]


FALLBACK_LOGIC_GLYPH = "*"
LOGIC_MODULE_ORDER = (
    "density",
    "average_degree",
    "average_path_length",
    "degree_centrality",
    "giant_component",
)
_MODULE_FILENAMES = (
    "density.py",
    "average_degree.py",
    "average_path_length.py",
    "degree_centrality.py",
    "giant_component.py",
)
_MODULE_SPECS_CACHE: dict[str, LogicModuleSpec] | None = None


def _registry_dir() -> Path:
    return Path(__file__).resolve().parent


def _implementations_dir() -> Path:
    return _registry_dir() / "implementations"


def _load_module_from_path(module_name: str, module_path: Path):
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Unable to load logic module from {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return module


def _coerce_param_spec(raw_spec: dict[str, Any]) -> LogicParamSpec:
    return LogicParamSpec(
        key=str(raw_spec["key"]),
        label=str(raw_spec["label"]),
        kind=str(raw_spec["kind"]),
        default=raw_spec.get("default"),
        min_value=raw_spec.get("min_value"),
        max_value=raw_spec.get("max_value"),
        step=raw_spec.get("step"),
        help_text=str(raw_spec.get("help_text", "")),
        options=tuple(str(value) for value in raw_spec.get("options", ())),
    )


def _load_module_specs() -> dict[str, LogicModuleSpec]:
    specs: dict[str, LogicModuleSpec] = {}
    registry_dir = _implementations_dir()
    for filename in _MODULE_FILENAMES:
        module_path = registry_dir / filename
        module_name = f"network_engine_reimagined_{module_path.stem}_logic_module"
        module = _load_module_from_path(module_name, module_path)
        if not hasattr(module, "get_module_definition"):
            raise RuntimeError(f"Logic module {module_path} does not expose get_module_definition()")
        definition = module.get_module_definition()
        parameter_schema = tuple(
            _coerce_param_spec(raw_param) for raw_param in definition.get("parameter_schema", [])
        )
        module_spec = LogicModuleSpec(
            module_id=str(definition["module_id"]),
            display_name=str(definition["display_name"]),
            glyph=str(definition.get("glyph", FALLBACK_LOGIC_GLYPH)).strip() or FALLBACK_LOGIC_GLYPH,
            description=str(definition.get("description", "")),
            category=str(definition.get("category", "metric")),
            supported_topologies=tuple(str(value) for value in definition.get("supported_topologies", ())),
            parameter_schema=parameter_schema,
            build_runtime=definition["build_runtime"],
        )
        specs[module_spec.module_id] = module_spec
    return specs


def get_logic_module_specs() -> dict[str, LogicModuleSpec]:
    global _MODULE_SPECS_CACHE
    if _MODULE_SPECS_CACHE is None:
        _MODULE_SPECS_CACHE = _load_module_specs()
    return dict(_MODULE_SPECS_CACHE)


def list_logic_module_specs() -> list[LogicModuleSpec]:
    specs = get_logic_module_specs()
    ordered_ids = [module_id for module_id in LOGIC_MODULE_ORDER if module_id in specs]
    return [specs[module_id] for module_id in ordered_ids]


def list_logic_module_specs_for_topology(topology: str) -> list[LogicModuleSpec]:
    normalized_topology = str(topology).strip()
    return [
        spec
        for spec in list_logic_module_specs()
        if normalized_topology in spec.supported_topologies
    ]


def get_logic_module_spec(module_id: str) -> LogicModuleSpec:
    specs = get_logic_module_specs()
    if module_id not in specs:
        supported = ", ".join(sorted(specs))
        raise ValueError(f"Unknown logic module '{module_id}'. Supported modules: {supported}")
    return specs[module_id]


def default_params_for_module(module_id: str) -> dict[str, Any]:
    module_spec = get_logic_module_spec(module_id)
    return {
        param_spec.key: param_spec.default
        for param_spec in module_spec.parameter_schema
        if param_spec.default is not None
    }


def normalize_module_params(module_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
    module_spec = get_logic_module_spec(module_id)
    raw_params = dict(params or {})
    normalized: dict[str, Any] = {}
    supported_keys = {param_spec.key for param_spec in module_spec.parameter_schema}
    unknown_keys = sorted(key for key in raw_params if key not in supported_keys)
    if unknown_keys:
        raise ValueError(
            f"Unknown params for logic module '{module_id}': {', '.join(unknown_keys)}"
        )

    for param_spec in module_spec.parameter_schema:
        value = raw_params.get(param_spec.key, param_spec.default)
        if param_spec.kind == "int":
            normalized[param_spec.key] = int(value)
        elif param_spec.kind == "float":
            normalized[param_spec.key] = float(value)
        elif param_spec.kind == "bool":
            normalized[param_spec.key] = bool(value)
        elif param_spec.kind == "select":
            selected = str(value)
            if param_spec.options and selected not in param_spec.options:
                raise ValueError(
                    f"Invalid value for logic module '{module_id}' param '{param_spec.key}': {selected}"
                )
            normalized[param_spec.key] = selected
        else:
            normalized[param_spec.key] = value

    return normalized


def build_logic_runtime(module_id: str, params: dict[str, Any] | None = None):
    normalized_params = normalize_module_params(module_id, params)
    module_spec = get_logic_module_spec(module_id)
    return module_spec.build_runtime(normalized_params)


def module_supports_termination(spec_or_module: LogicModuleSpec | str) -> bool:
    category = (
        spec_or_module.category
        if isinstance(spec_or_module, LogicModuleSpec)
        else get_logic_module_spec(str(spec_or_module)).category
    )
    return category in {"termination", "metric+termination"}


def module_supports_metric(spec_or_module: LogicModuleSpec | str) -> bool:
    category = (
        spec_or_module.category
        if isinstance(spec_or_module, LogicModuleSpec)
        else get_logic_module_spec(str(spec_or_module)).category
    )
    return category in {"metric", "metric+termination"}


def list_termination_modules() -> list[LogicModuleSpec]:
    return [
        spec
        for spec in list_logic_module_specs()
        if module_supports_termination(spec)
    ]


def list_metric_modules() -> list[LogicModuleSpec]:
    return [
        spec
        for spec in list_logic_module_specs()
        if module_supports_metric(spec)
    ]
