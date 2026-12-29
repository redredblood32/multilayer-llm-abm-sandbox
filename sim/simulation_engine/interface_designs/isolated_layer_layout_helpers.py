from __future__ import annotations

from typing import Any


def build_isolated_import_layout(
    standalone_nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Lay out imported elements in the topology editor's Plotly coordinates.

    Imported source coordinates are intentionally ignored. Agent children use
    the same adaptive ring geometry as a cluster created from the Elements
    toolbox. Generators use the editor's collision-aware placement after the
    imported cluster footprint.
    """
    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte

    normalized_nodes: list[dict[str, Any]] = []

    for node_def in list(standalone_nodes or []):
        normalized = {
            "element_id": str(node_def.get("element_id", "")).strip(),
            "element_type": str(node_def.get("element_type", "agent")).strip().lower(),
            "label": str(node_def.get("label", "")),
            "raw": dict(node_def),
        }
        normalized_nodes.append(normalized)

    if not normalized_nodes:
        return {
            "node_specs": [],
            "node_position_by_id": {},
            "layout_mode": "empty",
            "hub_position": None,
            "cluster_radius": float(pte.DEFAULT_CLUSTER_RADIUS),
            "cluster_base_radius": float(pte.DEFAULT_CLUSTER_RADIUS),
            "cluster_ring_radii": [],
            "coordinate_system": "plotly",
        }

    agent_nodes = [
        node
        for node in normalized_nodes
        if node["element_type"] != pte.NODE_GENERATOR
    ]
    generator_nodes = [
        node
        for node in normalized_nodes
        if node["element_type"] == pte.NODE_GENERATOR
    ]
    layout_layer = pte.layer_container(layer_id=1)
    relative_agent_layout = (
        pte.adaptive_cluster_layout(
            0.0,
            0.0,
            len(agent_nodes),
            pte.DEFAULT_CLUSTER_RADIUS,
        )
        if agent_nodes
        else None
    )
    hub_position = (
        pte.next_node_position(
            layout_layer,
            footprint_radius=(
                relative_agent_layout.outer_radius
                + pte.STANDALONE_FOOTPRINT_RADIUS
            ),
        )
        if relative_agent_layout is not None
        else None
    )
    agent_layout = (
        pte.adaptive_cluster_layout(
            hub_position[0],
            hub_position[1],
            len(agent_nodes),
            pte.DEFAULT_CLUSTER_RADIUS,
        )
        if hub_position is not None
        else None
    )
    agent_positions = list(agent_layout.positions) if agent_layout is not None else []
    position_by_id = {
        str(node["element_id"]): position
        for node, position in zip(agent_nodes, agent_positions, strict=False)
    }
    if hub_position is not None:
        layout_hub_id = "cluster-import__layout-preview"
        layout_layer.nodes.append(
            pte.make_node(
                node_id=layout_hub_id,
                kind=pte.NODE_CLUSTER,
                layer_id=1,
                label="Imported Cluster",
                x=hub_position[0],
                y=hub_position[1],
            )
        )
        layout_layer.cluster_membership[layout_hub_id] = set()
        for index, (node, position) in enumerate(
            zip(agent_nodes, agent_positions, strict=False)
        ):
            preview_id = f"agent-layout-preview-{index}"
            layout_layer.nodes.append(
                pte.make_node(
                    node_id=preview_id,
                    kind=pte.NODE_AGENT,
                    layer_id=1,
                    label=str(node["label"]),
                    x=position[0],
                    y=position[1],
                )
            )
            layout_layer.cluster_membership[layout_hub_id].add(preview_id)

    for index, node in enumerate(generator_nodes):
        position = pte.next_node_position(layout_layer)
        position_by_id[str(node["element_id"])] = position
        layout_layer.nodes.append(
            pte.make_node(
                node_id=f"generator-layout-preview-{index}",
                kind=pte.NODE_GENERATOR,
                layer_id=1,
                label=str(node["label"]),
                x=position[0],
                y=position[1],
            )
        )

    node_specs: list[dict[str, Any]] = []
    for node in normalized_nodes:
        x_pos, y_pos = position_by_id[str(node["element_id"])]
        node_specs.append({**node, "x": float(x_pos), "y": float(y_pos)})

    return {
        "node_specs": node_specs,
        "node_position_by_id": {
            str(spec["element_id"]): (float(spec["x"]), float(spec["y"]))
            for spec in node_specs
        },
        "layout_mode": (
            "adaptive_cluster_rings"
            if agent_layout is not None and len(agent_layout.ring_radii) > 1
            else "default_cluster_circular"
        ),
        "hub_position": hub_position,
        "cluster_radius": float(
            agent_layout.outer_radius
            if agent_layout is not None
            else pte.DEFAULT_CLUSTER_RADIUS
        ),
        "cluster_base_radius": float(pte.DEFAULT_CLUSTER_RADIUS),
        "cluster_ring_radii": list(
            agent_layout.ring_radii if agent_layout is not None else ()
        ),
        "coordinate_system": "plotly",
    }
