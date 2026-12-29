"""Export network-engine results to the simulation handoff JSON contract.

Functions:
    export_layer_run_result_to_json: Serialize a LayerRunResult to the
        isolated-layer handoff JSON schema.
    export_inter_layer_order_result_to_json: Serialize an
        InterLayerOrderResult to the cross-layer handoff JSON schema.
    export_sequential_network_result: Convenience wrapper that exports
        all isolated and cross-layer results from a SequentialNetworkResult.
"""

from __future__ import annotations

from typing import Any


def _export_element_id(
    agent_id: Any,
    grounding_by_agent_id: dict[int, dict[str, Any]] | None,
) -> str:
    if grounding_by_agent_id is None:
        return f"agent-{agent_id}"
    try:
        grounding = grounding_by_agent_id[agent_id]
    except KeyError as exc:
        raise ValueError(
            f"Missing grounding record for exported agent_id {agent_id}."
        ) from exc
    return str(grounding["element_id"])


def export_layer_run_result_to_json(
    result,
    grid_size: int,
    canvas_width: int = 1400,
    canvas_height: int = 800,
    profile_override_by_agent_id: dict[int, str] | None = None,
    grounding_by_agent_id: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert a ``LayerRunResult`` to the isolated-layer handoff JSON.

    Args:
        result: A ``LayerRunResult`` instance from the network engine.
        grid_size: Grid dimension used during the network simulation, needed
            for projecting ``(row, col)`` grid coordinates to ``(x, y)``
            screen coordinates.
        canvas_width: Target canvas pixel width for coordinate projection.
        canvas_height: Target canvas pixel height for coordinate projection.

    Returns:
        JSON-serializable dictionary conforming to the ``isolated_layer_network``
        handoff contract.
    """
    denom_x = max(grid_size - 1, 1)
    denom_y = max(grid_size - 1, 1)

    standalone_nodes: list[dict[str, Any]] = []
    for agent_id, meta in result.agent_metadata.items():
        row, col = result.final_positions.get(agent_id, (0, 0))
        x = int((col / denom_x) * canvas_width)
        y = int((row / denom_y) * canvas_height)
        profile_value = meta.get("profile", "")
        agent_type = str(meta.get("type", result.agent_type))
        pathways = None
        element_id = _export_element_id(agent_id, grounding_by_agent_id)
        if grounding_by_agent_id is not None:
            if agent_id not in grounding_by_agent_id:
                raise ValueError(
                    f"Missing grounding record for exported agent_id {agent_id}."
                )
            grounding = grounding_by_agent_id[agent_id]
            profile_value = grounding["profile"]
            pathways = grounding.get("pathways")
            agent_type = str(grounding["agent_type"])
            element_id = str(grounding["element_id"])
        if profile_override_by_agent_id is not None:
            if agent_id not in profile_override_by_agent_id:
                raise ValueError(
                    f"Missing profile override for exported agent_id {agent_id}."
                )
            profile_value = profile_override_by_agent_id[agent_id]
        standalone_nodes.append({
            "element_id": element_id,
            "element_type": "agent",
            "agent_type": agent_type,
            "label": f"{result.agent_type}:{agent_id}",
            "profile": profile_value,
            "pathways": pathways,
            "x": x,
            "y": y,
        })

    edges: list[dict[str, Any]] = []
    for source, target, attrs in result.directed_graph.edges(data=True):
        edge_entry: dict[str, Any] = {
            "source_element_id": _export_element_id(source, grounding_by_agent_id),
            "target_element_id": _export_element_id(target, grounding_by_agent_id),
        }
        reasoning = attrs.get("reasoning")
        if reasoning:
            edge_entry["reasoning"] = str(reasoning)
        edges.append(edge_entry)

    return {
        "meta": {
            "kind": "isolated_layer_network",
            "layer_key": result.layer_id,
            "layer_label": f"Layer {result.layer_id}",
            "source_system": "network_engine_reimagined",
        },
        "network": {
            "clusters": [],
            "standalone_nodes": standalone_nodes,
            "edges": edges,
        },
    }


def export_inter_layer_order_result_to_json(
    result,
    grounding_by_agent_id: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert an ``InterLayerOrderResult`` to the cross-layer handoff JSON.

    Args:
        result: An ``InterLayerOrderResult`` instance from the network engine.

    Returns:
        JSON-serializable dictionary conforming to the ``cross_layer_network``
        handoff contract.
    """
    participants: list[dict[str, Any]] = []
    for agent_id, meta in result.agent_metadata.items():
        origin_layer = meta.get("movement_layer", "")
        if origin_layer == result.bottom_layer_id:
            role = "bottom"
        elif origin_layer == result.top_layer_id:
            role = "top"
        else:
            role = meta.get("type", "bottom")
        participants.append({
            "element_id": _export_element_id(agent_id, grounding_by_agent_id),
            "origin_layer_key": origin_layer,
            "role": role,
        })

    edges: list[dict[str, Any]] = []
    for source, target, attrs in result.directed_graph.edges(data=True):
        edge_entry: dict[str, Any] = {
            "source_element_id": _export_element_id(source, grounding_by_agent_id),
            "target_element_id": _export_element_id(target, grounding_by_agent_id),
        }
        reasoning = attrs.get("reasoning")
        if reasoning:
            edge_entry["reasoning"] = str(reasoning)
        edges.append(edge_entry)

    synthetic_layer_key = f"cross__{result.bottom_layer_id}__{result.top_layer_id}"

    return {
        "meta": {
            "kind": "cross_layer_network",
            "order_id": result.order_id,
            "layer_label": f"Cross {result.bottom_layer_id} -> {result.top_layer_id}",
            "source_system": "network_engine_reimagined",
        },
        "cross_layer_network": {
            "synthetic_layer_key": synthetic_layer_key,
            "bottom_layer_key": result.bottom_layer_id,
            "top_layer_key": result.top_layer_id,
            "participants": participants,
            "edges": edges,
        },
    }


def export_sequential_network_result(
    result,
    grid_size: int,
    canvas_width: int = 1400,
    canvas_height: int = 800,
    profile_override_by_agent_id: dict[int, str] | None = None,
    grounding_by_agent_id: dict[int, dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Export all results from a ``SequentialNetworkResult``.

    Args:
        result: A ``SequentialNetworkResult`` instance.
        grid_size: Grid dimension used during simulation.
        canvas_width: Target canvas pixel width.
        canvas_height: Target canvas pixel height.

    Returns:
        Dictionary with ``"isolated_layers"`` and ``"cross_layers"`` lists,
        each containing handoff JSON dicts ready for file-write or upload.
    """
    isolated = [
        export_layer_run_result_to_json(
            lr,
            grid_size,
            canvas_width,
            canvas_height,
            profile_override_by_agent_id=profile_override_by_agent_id,
            grounding_by_agent_id=grounding_by_agent_id,
        )
        for lr in result.isolated_layer_results
    ]
    cross = [
        export_inter_layer_order_result_to_json(
            ilr,
            grounding_by_agent_id=grounding_by_agent_id,
        )
        for ilr in result.inter_layer_results
    ]
    return {
        "meta": {
            "kind": "unified_network",
            "source_system": "network_engine_reimagined",
        },
        "isolated_layers": isolated,
        "cross_layers": cross,
    }
