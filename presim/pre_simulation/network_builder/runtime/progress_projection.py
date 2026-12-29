"""Pure progress reducer shared by the Network worker and Streamlit UI."""

from __future__ import annotations

from typing import Any, Mapping

from .execution_runtime import normalize_connection_contract


MAJOR_ORDER = {"preparing": 0, "within": 1, "between": 2, "saving": 3}
PHASES = {
    "preparing": {
        "label": "Preparing network build",
        "description": "Loading the locked population and preparing the network settings.",
        "steps": (("preparing.load", "Load agent population"), ("preparing.settings", "Apply network settings")),
    },
    "within": {
        "label": "Building within-type networks",
        "description": "Collecting encounters and creating connections within each agent type.",
    },
    "between": {
        "label": "Building between-type connections",
        "description": "Collecting encounters and creating connections between agent types.",
    },
    "saving": {
        "label": "Saving network",
        "description": "Packaging the completed network and saving it to the active project.",
        "steps": (("saving.package", "Package network results"), ("saving.publish", "Publish network to project")),
    },
}


def progress_steps(major_key: str, context: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    if major_key in {"preparing", "saving"}:
        return tuple(PHASES[major_key]["steps"])
    if major_key == "within":
        rows = [("within.collect", "Collect within-type encounters")]
        if bool(context.get("within_llm_required")):
            rows.append(("within.evaluate", "Evaluate connection rules"))
        rows.append(("within.create", "Create within-type connections"))
        return tuple(rows)
    if major_key == "between":
        rows = [("between.collect", "Collect between-type encounters")]
        if bool(context.get("between_llm_required")):
            rows.append(("between.evaluate", "Evaluate connection rules"))
        rows.append(("between.create", "Create between-type connections"))
        return tuple(rows)
    return ()


def progress_context(request: Mapping[str, Any]) -> dict[str, Any]:
    manifest = dict(request.get("source_manifest") or {})
    design = dict(request.get("design") or {})
    contracts = {
        str(name): normalize_connection_contract(payload)
        for name, payload in dict(design.get("contract_assignments") or {}).items()
    }
    order_payloads = list(dict(design.get("inter_layer_orders") or {}).get("orders") or [])
    orders = [
        {
            "order_id": str(dict(payload or {}).get("order_id") or f"order_{index}"),
            "bottom_layer_id": str(dict(payload or {}).get("bottom_layer_id") or ""),
            "top_layer_id": str(dict(payload or {}).get("top_layer_id") or ""),
            "index": index,
        }
        for index, payload in enumerate(order_payloads, start=1)
    ]
    type_names = list(
        dict.fromkeys(str(agent.get("agent_type") or "") for agent in manifest.get("agents") or [])
    )
    within_count = sum(payload["name"] not in {"no_llm", "no_network"} for payload in contracts.values())
    between_count = sum(
        normalize_connection_contract(dict(payload or {}))["name"] not in {"no_llm", "no_network"}
        for payload in order_payloads
    )
    return {
        "agent_count": len(manifest.get("agents") or []),
        "type_names": type_names,
        "type_count": len(type_names),
        "orders": orders,
        "order_count": len(orders),
        "within_llm_required": within_count > 0,
        "within_llm_scope_count": within_count,
        "between_llm_required": between_count > 0,
        "between_llm_scope_count": between_count,
    }


def initial_snapshot(context: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "major_key": "preparing",
        "active_minor_key": "preparing.load",
        "completed_minor_keys": [],
        "detail": f"{int(context.get('agent_count', 0) or 0)} agents · {int(context.get('type_count', 0) or 0)} agent types",
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
    }


def advance(
    snapshot: Mapping[str, Any] | None,
    context: Mapping[str, Any],
    *,
    major_key: str,
    active_minor_key: str | None,
    detail: str = "",
    complete_major: bool = False,
) -> dict[str, Any]:
    current = dict(snapshot or {})
    if str(current.get("state") or "running") != "running" or major_key not in MAJOR_ORDER:
        return current
    current_major = str(current.get("major_key") or "")
    if current_major in MAJOR_ORDER and MAJOR_ORDER[major_key] < MAJOR_ORDER[current_major]:
        return current
    keys = [key for key, _label in progress_steps(major_key, context)]
    if active_minor_key is not None and active_minor_key not in keys:
        return current
    same = current_major == major_key
    if same and current.get("active_minor_key") is None:
        if complete_major and detail:
            current["detail"] = str(detail)
        return current
    completed = set(current.get("completed_minor_keys", []) if same else [])
    prior_active = str(current.get("active_minor_key") or "")
    if same and prior_active in keys and active_minor_key in keys:
        if keys.index(active_minor_key) < keys.index(prior_active):
            return current
    if complete_major:
        completed.update(keys)
        next_active = None
    else:
        next_active = active_minor_key
        if active_minor_key in keys:
            completed.update(keys[: keys.index(active_minor_key)])
            completed.discard(active_minor_key)
    return {
        "major_key": major_key,
        "active_minor_key": next_active,
        "completed_minor_keys": [key for key in keys if key in completed],
        "detail": str(detail or current.get("detail") or ""),
        "state": "running",
        "terminal_label": "",
        "terminal_description": "",
    }


def terminal_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    state: str,
    label: str,
    description: str,
) -> dict[str, Any]:
    current = dict(snapshot or {})
    return {
        "major_key": state,
        "active_minor_key": None,
        "completed_minor_keys": list(current.get("completed_minor_keys") or []),
        "detail": "",
        "state": state,
        "terminal_label": str(label),
        "terminal_description": str(description),
    }


def after_phase(snapshot: Mapping[str, Any], context: Mapping[str, Any], label: str) -> dict[str, Any]:
    normalized = str(label or "").strip()
    if normalized in {"Load sandbox inputs", "Load agent population"}:
        return advance(snapshot, context, major_key="preparing", active_minor_key="preparing.load")
    if normalized == "Apply network settings":
        return advance(snapshot, context, major_key="preparing", active_minor_key="preparing.settings")
    if normalized in {"Isolated layer execution", "Isolated and between-type execution"}:
        return advance(snapshot, context, major_key="within", active_minor_key="within.collect", detail=f"Preparing {int(context.get('type_count', 0) or 0)} agent types")
    if normalized == "Build result package":
        return advance(snapshot, context, major_key="saving", active_minor_key="saving.package", detail="Combining completed network results")
    return dict(snapshot)


def _connection_minor(major: str, context: Mapping[str, Any], *, evaluation: bool) -> str:
    return f"{major}.evaluate" if evaluation and bool(context.get(f"{major}_llm_required")) else f"{major}.create"


def _order_context(context: Mapping[str, Any], event: Mapping[str, Any]) -> tuple[int, int, str]:
    order_id = str(event.get("order_id") or "")
    orders = list(context.get("orders") or [])
    match = next((dict(item) for item in orders if str(item.get("order_id")) == order_id), {})
    index = int(event.get("order_index") or match.get("index") or 1)
    total = int(event.get("order_total") or len(orders) or 1)
    bottom = str(event.get("bottom_layer_id") or match.get("bottom_layer_id") or "Source")
    top = str(event.get("top_layer_id") or match.get("top_layer_id") or "Target")
    return index, total, f"{bottom} → {top}"


def after_sequence_event(snapshot: Mapping[str, Any], context: Mapping[str, Any], event: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(event.get("kind") or "")
    current_major = str(snapshot.get("major_key") or "")
    if kind == "sequence_started":
        return advance(snapshot, context, major_key="within", active_minor_key="within.collect", detail=f"Preparing {int(context.get('type_count', 0) or 0)} agent types")
    if kind == "layer_run_started":
        index = int(event.get("layer_index", 1) or 1)
        total = int(event.get("layer_total", context.get("type_count", 1)) or 1)
        return advance(snapshot, context, major_key="within", active_minor_key="within.collect", detail=f"Type {index}/{total}: {str(event.get('layer_id') or 'Agent type')}")
    if kind == "layer_movement_prepared":
        index = int(event.get("layer_index", 1) or 1)
        total = int(event.get("layer_total", context.get("type_count", 1)) or 1)
        if index < total:
            return dict(snapshot)
        minor = _connection_minor("within", context, evaluation=True)
        count = int(context.get("within_llm_scope_count", 0) or 0)
        detail = f"Checking connections across {count} agent types" if minor == "within.evaluate" else "Creating within-type connections"
        return advance(snapshot, context, major_key="within", active_minor_key=minor, detail=detail)
    if kind == "inter_layer_started":
        return advance(snapshot, context, major_key="between", active_minor_key="between.collect", detail=f"Preparing {int(context.get('order_count', 0) or 0)} connections")
    if kind == "inter_layer_order_started":
        index, total, label = _order_context(context, event)
        return advance(snapshot, context, major_key="between", active_minor_key="between.collect", detail=f"Connection {index}/{total}: {label}")
    if kind == "inter_layer_order_movement_prepared":
        index, total, _label = _order_context(context, event)
        if index < total:
            return dict(snapshot)
        minor = _connection_minor("between", context, evaluation=True)
        count = int(context.get("between_llm_scope_count", 0) or 0)
        detail = f"Checking connections across {count} between-type rules" if minor == "between.evaluate" else "Creating between-type connections"
        return advance(snapshot, context, major_key="between", active_minor_key=minor, detail=detail)
    if kind in {"isolated_llm_pool_started", "inter_layer_llm_pool_started"}:
        major = "within" if kind.startswith("isolated_") else "between"
        return advance(snapshot, context, major_key=major, active_minor_key=f"{major}.evaluate", detail=f"Checking {int(event.get('llm_request_count', 0) or 0)} connection groups")
    if kind in {"isolated_llm_pool_completed", "inter_layer_llm_pool_completed"}:
        major = "within" if kind.startswith("isolated_") else "between"
        return advance(snapshot, context, major_key=major, active_minor_key=f"{major}.create", detail="Connection checks complete")
    if kind == "homophily_started":
        major = "between" if event.get("order_id") else "within"
        return advance(snapshot, context, major_key=major, active_minor_key=f"{major}.evaluate", detail=f"Checking {int(event.get('llm_request_count', 0) or 0)} connection groups")
    if kind == "result_assembly_started" and current_major in {"within", "between"}:
        return advance(snapshot, context, major_key=current_major, active_minor_key=f"{current_major}.create", detail=f"Creating {current_major}-type connections")
    if kind == "layer_run_completed":
        count = int(event.get("connection_edge_count", 0) or 0)
        return advance(snapshot, context, major_key="within", active_minor_key="within.create", detail=f"{count} connections created for {str(event.get('layer_id') or 'agent type')}")
    if kind == "inter_layer_order_completed":
        return advance(snapshot, context, major_key="between", active_minor_key="between.create", detail=f"{int(event.get('connection_edge_count', 0) or 0)} connections created")
    if kind in {"result_assembly_completed", "sequence_completed"}:
        if current_major != "within":
            return dict(snapshot)
        return advance(snapshot, context, major_key="within", active_minor_key=None, detail=f"{int(event.get('connection_edge_count', 0) or 0)} within-type connections created", complete_major=True)
    if kind == "inter_layer_completed":
        return advance(snapshot, context, major_key="between", active_minor_key=None, detail=f"{int(event.get('connection_edge_count', 0) or 0)} between-type connections created", complete_major=True)
    return dict(snapshot)


def after_movement_event(snapshot: Mapping[str, Any], context: Mapping[str, Any], event: Mapping[str, Any]) -> dict[str, Any]:
    step = int(event.get("step_index", 0) or 0)
    met = int(event.get("met_pair_count", 0) or 0)
    if str(event.get("order_id") or "").strip():
        index, total, label = _order_context(context, event)
        return advance(snapshot, context, major_key="between", active_minor_key="between.collect", detail=f"Connection {index}/{total}: {label} · Step {step} · {met} encounters")
    layer = str(event.get("active_layer_id") or event.get("layer_id") or "Agent type")
    index = int(event.get("active_layer_index") or event.get("layer_index") or 1)
    total = int(event.get("active_layer_total") or event.get("layer_total") or context.get("type_count") or 1)
    return advance(snapshot, context, major_key="within", active_minor_key="within.collect", detail=f"Type {index}/{total}: {layer} · Step {step} · {met} encounters")


__all__ = [
    "MAJOR_ORDER", "PHASES", "advance", "after_movement_event",
    "after_phase", "after_sequence_event", "initial_snapshot", "progress_context",
    "progress_steps", "terminal_snapshot",
]
