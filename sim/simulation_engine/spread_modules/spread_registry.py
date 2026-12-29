from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from simulation_engine.spread_modules.base_module import SpreadModuleSpec, SpreadParamSpec, SpreadRunRequest


DEFAULT_SPREAD_MODULE_ID = "spread_module"
FALLBACK_SPREAD_GLYPH = "~"
_MODULE_FILENAMES = ("spread_module_one.py", "random_activation_module.py")
TRANSITION_PARAMETER_KINDS = ("delay", "probability", "threshold")
_MODULE_SPECS_CACHE: dict[str, SpreadModuleSpec] | None = None
_MODULE_REQUEST_BUILDERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], SpreadRunRequest]] = {}
_MODULE_TRANSITION_PARAMETER_KINDS: dict[str, tuple[str, ...]] = {}


def _registry_dir() -> Path:
    return Path(__file__).resolve().parent


def _load_module_from_path(module_name: str, module_path: Path):
    existing_module = sys.modules.get(module_name)
    if (
        existing_module is not None
        and getattr(existing_module, "__file__", None) == str(module_path)
        and hasattr(existing_module, "get_module_definition")
    ):
        return existing_module
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Unable to load spread module from {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return module


def _coerce_param_spec(raw_spec: dict[str, Any]) -> SpreadParamSpec:
    return SpreadParamSpec(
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


def _load_module_specs() -> dict[str, SpreadModuleSpec]:
    specs: dict[str, SpreadModuleSpec] = {}
    request_builders: dict[str, Callable[[dict[str, Any], dict[str, Any]], SpreadRunRequest]] = {}
    transition_parameter_kinds: dict[str, tuple[str, ...]] = {}
    implementations_dir = _registry_dir() / "implementations"
    for filename in _MODULE_FILENAMES:
        module_path = implementations_dir / filename
        module_name = (
            "simulation_engine.spread_modules.implementations."
            f"{module_path.stem}"
        )
        module = _load_module_from_path(module_name, module_path)
        if not hasattr(module, "get_module_definition"):
            raise RuntimeError(f"Spread module {module_path} does not expose get_module_definition()")
        definition = module.get_module_definition()
        parameter_schema = tuple(
            _coerce_param_spec(raw_param) for raw_param in definition.get("parameter_schema", [])
        )
        module_spec = SpreadModuleSpec(
            module_id=str(definition["module_id"]),
            display_name=str(definition["display_name"]),
            glyph=str(definition.get("glyph", FALLBACK_SPREAD_GLYPH)).strip() or FALLBACK_SPREAD_GLYPH,
            description=str(definition.get("description", "")),
            parameter_schema=parameter_schema,
            run_module=definition["run_module"],
        )
        specs[module_spec.module_id] = module_spec
        request_builder = definition.get("request_builder")
        if request_builder is not None:
            request_builders[module_spec.module_id] = request_builder
        declared_transition_kinds = tuple(
            str(kind) for kind in definition.get("transition_parameter_kinds", ())
        )
        if declared_transition_kinds:
            unknown_kinds = sorted(set(declared_transition_kinds) - set(TRANSITION_PARAMETER_KINDS))
            if unknown_kinds:
                raise ValueError(
                    f"Spread module '{module_spec.module_id}' declares unknown transition "
                    f"parameter kinds: {unknown_kinds}. Supported kinds: {list(TRANSITION_PARAMETER_KINDS)}"
                )
            transition_parameter_kinds[module_spec.module_id] = declared_transition_kinds
    _MODULE_REQUEST_BUILDERS.clear()
    _MODULE_REQUEST_BUILDERS.update(request_builders)
    _MODULE_TRANSITION_PARAMETER_KINDS.clear()
    _MODULE_TRANSITION_PARAMETER_KINDS.update(transition_parameter_kinds)
    return specs


def get_spread_module_specs() -> dict[str, SpreadModuleSpec]:
    global _MODULE_SPECS_CACHE
    if _MODULE_SPECS_CACHE is None:
        _MODULE_SPECS_CACHE = _load_module_specs()
    return dict(_MODULE_SPECS_CACHE)


def list_spread_module_specs() -> list[SpreadModuleSpec]:
    specs = get_spread_module_specs()
    ordered_ids = [DEFAULT_SPREAD_MODULE_ID] + sorted(
        module_id for module_id in specs if module_id != DEFAULT_SPREAD_MODULE_ID
    )
    return [specs[module_id] for module_id in ordered_ids]


def get_spread_module_spec(module_id: str) -> SpreadModuleSpec:
    specs = get_spread_module_specs()
    normalized_module_id = str(module_id).strip()
    if normalized_module_id not in specs:
        supported = ", ".join(sorted(specs))
        raise ValueError(f"Unknown spread module '{module_id}'. Supported modules: {supported}")
    return specs[normalized_module_id]


def default_params_for_module(module_id: str) -> dict[str, Any]:
    module_spec = get_spread_module_spec(module_id)
    return {
        param_spec.key: param_spec.default
        for param_spec in module_spec.parameter_schema
        if param_spec.default is not None
    }


def normalize_module_params(module_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
    module_spec = get_spread_module_spec(module_id)
    raw_params = dict(params or {})
    normalized: dict[str, Any] = {}
    supported_keys = {param_spec.key for param_spec in module_spec.parameter_schema}
    unknown_keys = sorted(key for key in raw_params if key not in supported_keys)
    if unknown_keys:
        raise ValueError(
            f"Unknown params for spread module '{module_id}': {', '.join(unknown_keys)}"
        )

    for param_spec in module_spec.parameter_schema:
        value = raw_params.get(param_spec.key, param_spec.default)
        if param_spec.kind == "int":
            normalized_value = int(value)
        elif param_spec.kind == "float":
            normalized_value = float(value)
        elif param_spec.kind == "bool":
            normalized_value = bool(value)
        elif param_spec.kind == "select":
            normalized_value = str(value)
            if param_spec.options and normalized_value not in param_spec.options:
                raise ValueError(
                    f"Invalid value for spread module '{module_id}' param '{param_spec.key}': "
                    f"{normalized_value}"
                )
        else:
            normalized_value = value

        if param_spec.min_value is not None and normalized_value < param_spec.min_value:
            raise ValueError(
                f"Spread module '{module_id}' param '{param_spec.key}' must be >= {param_spec.min_value}"
            )
        if param_spec.max_value is not None and normalized_value > param_spec.max_value:
            raise ValueError(
                f"Spread module '{module_id}' param '{param_spec.key}' must be <= {param_spec.max_value}"
            )
        normalized[param_spec.key] = normalized_value

    return normalized


def request_builder_for_module(module_id: str) -> Callable[[dict[str, Any], dict[str, Any]], SpreadRunRequest] | None:
    """Optional module hook that assembles the module's request from base kwargs and params."""
    get_spread_module_spec(module_id)
    return _MODULE_REQUEST_BUILDERS.get(str(module_id).strip())


def transition_parameter_kinds_for_module(module_id: str) -> tuple[str, ...] | None:
    """Transition parameter kinds a module consumes; None means all of them."""
    get_spread_module_spec(module_id)
    return _MODULE_TRANSITION_PARAMETER_KINDS.get(str(module_id).strip())


def _normalize_request_for_module(module_id: str, request: SpreadRunRequest) -> SpreadRunRequest:
    module_spec = get_spread_module_spec(module_id)
    request_field_names = {field.name for field in fields(request)}
    schema_keys_on_request = {
        param_spec.key
        for param_spec in module_spec.parameter_schema
        if param_spec.key in request_field_names
    }
    normalized_params = normalize_module_params(
        module_id,
        {key: getattr(request, key) for key in schema_keys_on_request},
    )
    return replace(
        request,
        **{
            key: value
            for key, value in normalized_params.items()
            if key in request_field_names
        },
    )


def run_spread_module(module_id: str, request: SpreadRunRequest):
    module_spec = get_spread_module_spec(module_id)
    normalized_request = _normalize_request_for_module(module_id, request)
    return module_spec.run_module(normalized_request)
