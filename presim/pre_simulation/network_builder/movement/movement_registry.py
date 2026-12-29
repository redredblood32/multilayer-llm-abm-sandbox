from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class MovementParamSpec:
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
class MovementModuleSpec:
    module_id: str
    display_name: str
    glyph: str
    description: str
    allows_cell_overlap: bool
    demo_config: dict[str, Any]
    parameter_schema: tuple[MovementParamSpec, ...]
    build_runtime: Callable[[str, dict[str, Any], list[int], dict[int, tuple[int, int]]], Any]
    build_preview_overlays: Callable[
        [str, dict[str, Any], list[int], dict[int, tuple[int, int]], int, int, str],
        list[dict[str, Any]],
    ] | None = None


DEFAULT_MOVEMENT_MODULE_ID = "random_walk"
FALLBACK_MOVEMENT_GLYPH = "◻"
MOVEMENT_GIF_SUBDIR = Path("assets") / "movement_gifs"
DEFAULT_MOVEMENT_GIF_FILENAME = "default.gif"
DEFAULT_MODULE_DEMO_CONFIG: dict[str, Any] = {
    "grid_size": 12,
    "subgrid_size": 12,
    "agent_count": 20,
    "steps": 36,
    "seed": 42,
    "fps": 8,
    "dpi": 120,
    "module_params": {},
}
_MODULE_FILENAMES = ("random_walk.py", "Expansion_collapse.py", "subgrid_expand_collapse.py")
_MODULE_SPECS_CACHE: dict[str, MovementModuleSpec] | None = None


def _registry_dir() -> Path:
    return Path(__file__).resolve().parent


def _implementations_dir() -> Path:
    return _registry_dir() / "implementations"


def _load_module_from_path(module_name: str, module_path: Path):
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Unable to load movement module from {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return module


def _coerce_param_spec(raw_spec: dict[str, Any]) -> MovementParamSpec:
    options = tuple(str(value) for value in raw_spec.get("options", ()))
    return MovementParamSpec(
        key=str(raw_spec["key"]),
        label=str(raw_spec["label"]),
        kind=str(raw_spec["kind"]),
        default=raw_spec.get("default"),
        min_value=raw_spec.get("min_value"),
        max_value=raw_spec.get("max_value"),
        step=raw_spec.get("step"),
        help_text=str(raw_spec.get("help_text", "")),
        options=options,
    )


def _load_module_specs() -> dict[str, MovementModuleSpec]:
    specs: dict[str, MovementModuleSpec] = {}
    registry_dir = _implementations_dir()
    for filename in _MODULE_FILENAMES:
        module_path = registry_dir / filename
        module_name = f"network_engine_reimagined_{module_path.stem}_movement_module"
        module = _load_module_from_path(module_name, module_path)
        if not hasattr(module, "get_module_definition"):
            raise RuntimeError(f"Movement module {module_path} does not expose get_module_definition()")
        definition = module.get_module_definition()
        parameter_schema = tuple(
            _coerce_param_spec(raw_param) for raw_param in definition.get("parameter_schema", [])
        )
        module_spec = MovementModuleSpec(
            module_id=str(definition["module_id"]),
            display_name=str(definition["display_name"]),
            glyph=str(definition.get("glyph", FALLBACK_MOVEMENT_GLYPH)).strip() or FALLBACK_MOVEMENT_GLYPH,
            description=str(definition.get("description", "")),
            allows_cell_overlap=bool(definition.get("allows_cell_overlap", False)),
            demo_config=dict(definition.get("demo_config", {}) or {}),
            parameter_schema=parameter_schema,
            build_runtime=definition["build_runtime"],
            build_preview_overlays=definition.get("build_preview_overlays"),
        )
        specs[module_spec.module_id] = module_spec
    return specs


def get_movement_module_specs() -> dict[str, MovementModuleSpec]:
    global _MODULE_SPECS_CACHE
    if _MODULE_SPECS_CACHE is None:
        _MODULE_SPECS_CACHE = _load_module_specs()
    return dict(_MODULE_SPECS_CACHE)


def list_movement_module_specs() -> list[MovementModuleSpec]:
    specs = get_movement_module_specs()
    ordered_ids = [DEFAULT_MOVEMENT_MODULE_ID] + sorted(
        module_id for module_id in specs if module_id != DEFAULT_MOVEMENT_MODULE_ID
    )
    return [specs[module_id] for module_id in ordered_ids]


def get_movement_module_spec(module_id: str) -> MovementModuleSpec:
    specs = get_movement_module_specs()
    if module_id not in specs:
        supported = ", ".join(sorted(specs))
        raise ValueError(f"Unknown movement module '{module_id}'. Supported modules: {supported}")
    return specs[module_id]


def get_module_glyph(module_id: str, fallback_glyph: str = FALLBACK_MOVEMENT_GLYPH) -> str:
    specs = get_movement_module_specs()
    spec = specs.get(str(module_id))
    if spec is None:
        return fallback_glyph
    glyph = str(spec.glyph).strip()
    return glyph or fallback_glyph


def format_module_label(module_id: str, fallback_glyph: str = FALLBACK_MOVEMENT_GLYPH) -> str:
    specs = get_movement_module_specs()
    spec = specs.get(str(module_id))
    if spec is None:
        label = str(module_id).strip() or "movement"
        return f"{fallback_glyph} {label}"
    glyph = get_module_glyph(module_id, fallback_glyph=fallback_glyph)
    return f"{glyph} {spec.display_name}"


def get_module_gif_asset_path(module_id: str, *, create_dir: bool = False) -> Path:
    asset_dir = _registry_dir() / MOVEMENT_GIF_SUBDIR
    if create_dir:
        asset_dir.mkdir(parents=True, exist_ok=True)
    normalized = str(module_id).strip() or "movement"
    return asset_dir / f"{normalized}.gif"


def resolve_movement_gif_path(module_id: str) -> str | None:
    module_asset = get_module_gif_asset_path(module_id, create_dir=False)
    if module_asset.exists():
        return str(module_asset)

    asset_dir = _registry_dir() / MOVEMENT_GIF_SUBDIR
    fallback_asset = asset_dir / DEFAULT_MOVEMENT_GIF_FILENAME
    if fallback_asset.exists():
        return str(fallback_asset)

    return None


def get_module_demo_config(
    module_id: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    module_spec = get_movement_module_spec(module_id)
    merged = dict(DEFAULT_MODULE_DEMO_CONFIG)
    module_demo = dict(module_spec.demo_config or {})
    override_demo = dict(overrides or {})

    # Merge module-level defaults first, then call-site overrides.
    for source in (module_demo, override_demo):
        for key, value in source.items():
            if key == "module_params":
                continue
            merged[key] = value

    merged_module_params: dict[str, Any] = dict(default_params_for_module(module_id))
    merged_module_params.update(dict(module_demo.get("module_params", {}) or {}))
    merged_module_params.update(dict(override_demo.get("module_params", {}) or {}))
    merged["module_params"] = merged_module_params
    return merged


def module_allows_cell_overlap(module_id: str) -> bool:
    return bool(get_movement_module_spec(module_id).allows_cell_overlap)


def default_assignment_for_types(agent_types: list[str]) -> dict[str, dict[str, Any]]:
    return {
        str(agent_type): {
            "module_id": DEFAULT_MOVEMENT_MODULE_ID,
            "params": {},
        }
        for agent_type in agent_types
    }


def default_params_for_module(module_id: str) -> dict[str, Any]:
    module_spec = get_movement_module_spec(module_id)
    return {
        param_spec.key: param_spec.default
        for param_spec in module_spec.parameter_schema
        if param_spec.default is not None
    }


def normalize_module_params(module_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
    module_spec = get_movement_module_spec(module_id)
    raw_params = dict(params or {})
    normalized: dict[str, Any] = {}
    supported_keys = {param_spec.key for param_spec in module_spec.parameter_schema}
    unknown_keys = sorted(key for key in raw_params if key not in supported_keys)
    if unknown_keys:
        raise ValueError(
            f"Unknown params for movement module '{module_id}': {', '.join(unknown_keys)}"
        )

    for param_spec in module_spec.parameter_schema:
        if param_spec.key in raw_params:
            value = raw_params[param_spec.key]
        else:
            value = param_spec.default

        if param_spec.kind == "int":
            normalized[param_spec.key] = int(value)
        elif param_spec.kind == "float":
            normalized[param_spec.key] = float(value)
        elif param_spec.kind == "bool":
            normalized[param_spec.key] = bool(value)
        elif param_spec.kind == "select":
            selected = str(value)
            if param_spec.options and selected not in param_spec.options:
                selected = param_spec.options[0]
            normalized[param_spec.key] = selected
        else:
            normalized[param_spec.key] = value

    return normalized


def normalize_movement_assignments(
    participating_types: list[str],
    movement_assignments: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    source_assignments = dict(movement_assignments or {})
    for agent_type in participating_types:
        raw_assignment = dict(source_assignments.get(agent_type, {}))
        module_id = str(raw_assignment.get("module_id") or DEFAULT_MOVEMENT_MODULE_ID)
        params = normalize_module_params(module_id, raw_assignment.get("params"))
        assignments[str(agent_type)] = {
            "module_id": module_id,
            "params": params,
        }
    return assignments


def build_movement_runtime(
    module_id: str,
    agent_type: str,
    params: dict[str, Any] | None,
    agent_ids: list[int],
    initial_positions: dict[int, tuple[int, int]],
):
    module_spec = get_movement_module_spec(module_id)
    normalized_params = normalize_module_params(module_id, params)
    return module_spec.build_runtime(
        str(agent_type),
        normalized_params,
        list(agent_ids),
        dict(initial_positions),
    )


def build_preview_overlays(
    movement_assignments: dict[str, dict[str, Any]] | None,
    agent_ids_by_type: dict[str, list[int]],
    initial_positions: dict[int, tuple[int, int]],
    grid_size: int,
    subgrid_size: int,
    type_colors: dict[str, str],
) -> list[dict[str, Any]]:
    overlays: list[dict[str, Any]] = []
    assignments = normalize_movement_assignments(list(agent_ids_by_type.keys()), movement_assignments)
    for agent_type, assignment in assignments.items():
        module_spec = get_movement_module_spec(assignment["module_id"])
        if module_spec.build_preview_overlays is None:
            continue
        overlays.extend(
            module_spec.build_preview_overlays(
                agent_type,
                assignment["params"],
                list(agent_ids_by_type.get(agent_type, [])),
                dict(initial_positions),
                int(grid_size),
                int(subgrid_size),
                str(type_colors.get(agent_type, "#444444")),
            )
        )
    return overlays
