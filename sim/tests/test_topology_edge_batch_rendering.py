from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from typing import Any, Callable

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs.topology_action_transaction import (
    LazyRollbackTransaction,
)


EDGE_ORDER = (
    pte.EDGE_WITHIN_LAYER,
    pte.EDGE_CLUSTER_MEMBERSHIP,
    pte.EDGE_CROSS_LAYER,
)
EDGE_STYLES = {
    pte.EDGE_WITHIN_LAYER: ("#374151", 3.0),
    pte.EDGE_CLUSTER_MEMBERSHIP: ("#15803D", 3.0),
    pte.EDGE_CROSS_LAYER: ("#B91C1C", 5.0),
}


def _relationship_state() -> tuple[pte.TopologyEditorState, dict[str, str]]:
    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    pte.add_layer(state)
    a1 = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1, label="Agent one")
    a2 = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1, label="Agent two")
    g1 = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=1, label="Generator one")
    g1b = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=1, label="Generator peer")
    c1 = pte.add_cluster(state, layer_id=1, agent_count=3)
    c1_children = sorted(pte.get_layer(state, 1).cluster_membership[c1.id])
    a3 = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=2, label="Agent three")
    g2 = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=2, label="Generator two")
    c2 = pte.add_cluster(state, layer_id=2, agent_count=2)

    layer_one = pte.get_layer(state, 1)
    relationship_pairs = (
        (a1.id, a2.id),
        (a1.id, g1.id),
        (g1.id, a1.id),
        (g1.id, g1b.id),
        (c1.id, a2.id),
        (a2.id, c1.id),
        (g1.id, c1.id),
        (c1.id, g1.id),
    )
    layer_one.edges.extend(
        pte.make_edge(source, target, pte.EDGE_WITHIN_LAYER)
        for source, target in relationship_pairs
    )
    cross_pairs = (
        (a1.id, a3.id),
        (a1.id, g2.id),
        (g1.id, a3.id),
        (g1.id, g2.id),
        (c1.id, a3.id),
        (a1.id, c2.id),
        (g1.id, c2.id),
        (c1.id, g2.id),
    )
    layer_one.edges.extend(
        pte.make_edge(source, target, pte.EDGE_CROSS_LAYER)
        for source, target in cross_pairs
    )
    state.visible_layer_ids = {1, 2}
    state.selected_element_id = a1.id
    pte.touch_topology(state)
    pte.normalize_topology_editor_state(state)
    return state, {
        "a1": a1.id,
        "a2": a2.id,
        "a3": a3.id,
        "g1": g1.id,
        "g2": g2.id,
        "c1": c1.id,
        "c2": c2.id,
        "c1_child": c1_children[0],
    }


def _old_line_oracle(state: pte.TopologyEditorState) -> dict[str, list[dict[str, Any]]]:
    lookup = pte.node_by_id(state)
    visible_edges = pte.visible_edges(state)
    dense = (
        len(pte.visible_nodes(state)) > pte.DENSE_LAYER_NODE_THRESHOLD
        or len(visible_edges) > pte.DENSE_LAYER_EDGE_THRESHOLD
    )
    opacity = 0.28 if dense else 1.0
    grouped = {kind: [] for kind in EDGE_ORDER}
    for edge in visible_edges:
        source = lookup.get(str(edge.source))
        target = lookup.get(str(edge.target))
        if source is None or target is None:
            continue
        kind = pte.edge_kind(edge) or pte.EDGE_WITHIN_LAYER
        sx, sy = pte.node_xy(source)
        tx, ty = pte.node_xy(target)
        color, width = EDGE_STYLES[kind]
        grouped[kind].append(
            {
                "source": str(edge.source),
                "target": str(edge.target),
                "kind": kind,
                "xyz": (
                    (float(sx), float(tx)),
                    (float(sy), float(ty)),
                    (
                        float(pte.layer_z(pte.node_layer_id(source))),
                        float(pte.layer_z(pte.node_layer_id(target))),
                    ),
                ),
                "color": color,
                "width": width,
                "opacity": opacity,
                "hover": f"{edge.source} -> {edge.target}",
            }
        )
    return grouped


def _batched_line_records(figure: Any) -> dict[str, list[dict[str, Any]]]:
    grouped = {kind: [] for kind in EDGE_ORDER}
    for trace in figure.data:
        if trace.type != "scatter3d" or trace.mode != "lines":
            continue
        assert trace.customdata is None
        assert str(trace.name).endswith(" edges")
        kind = str(trace.name).removesuffix(" edges")
        assert kind in grouped
        xs = list(trace.x or [])
        ys = list(trace.y or [])
        zs = list(trace.z or [])
        hovertexts = list(trace.hovertext or [])
        assert len(xs) == len(ys) == len(zs) == len(hovertexts)
        assert len(xs) % 3 == 0
        assert str(trace.hovertemplate) == "%{hovertext}<extra></extra>"
        for index in range(0, len(xs), 3):
            assert xs[index + 2] is None
            assert ys[index + 2] is None
            assert zs[index + 2] is None
            assert hovertexts[index] == hovertexts[index + 1]
            assert hovertexts[index + 2] == ""
            source, target = str(hovertexts[index]).split(" -> ", 1)
            grouped[kind].append(
                {
                    "source": source,
                    "target": target,
                    "kind": kind,
                    "xyz": (
                        (float(xs[index]), float(xs[index + 1])),
                        (float(ys[index]), float(ys[index + 1])),
                        (float(zs[index]), float(zs[index + 1])),
                    ),
                    "color": str(trace.line.color),
                    "width": float(trace.line.width),
                    "opacity": float(trace.opacity),
                    "hover": str(hovertexts[index]),
                }
            )
    return grouped


def _old_direction_oracle(state: pte.TopologyEditorState) -> list[dict[str, Any]]:
    lookup = pte.node_by_id(state)
    visible_edges = pte.visible_edges(state)
    dense = (
        len(pte.visible_nodes(state)) > pte.DENSE_LAYER_NODE_THRESHOLD
        or len(visible_edges) > pte.DENSE_LAYER_EDGE_THRESHOLD
    )
    records: list[dict[str, Any]] = []
    for kind, color in (
        (pte.EDGE_WITHIN_LAYER, "#374151"),
        (pte.EDGE_CROSS_LAYER, "#B91C1C"),
    ):
        vectors = []
        for edge in visible_edges:
            if pte.edge_kind(edge) != kind:
                continue
            source = lookup[str(edge.source)]
            target = lookup[str(edge.target)]
            sx, sy = pte.node_xy(source)
            tx, ty = pte.node_xy(target)
            sz = pte.layer_z(pte.node_layer_id(source))
            tz = pte.layer_z(pte.node_layer_id(target))
            dx, dy, dz = tx - sx, ty - sy, tz - sz
            distance = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            vectors.append(
                (
                    sx + dx * 0.70,
                    sy + dy * 0.70,
                    sz + dz * 0.70,
                    dx / distance,
                    dy / distance,
                    dz / distance,
                )
            )
        if vectors:
            records.append(
                {
                    "kind": kind,
                    "color": color,
                    "opacity": 0.42 if dense else 1.0,
                    "vectors": vectors,
                }
            )
    return records


def _figure_directions(figure: Any) -> list[dict[str, Any]]:
    records = []
    kind_by_color = {
        "#374151": pte.EDGE_WITHIN_LAYER,
        "#B91C1C": pte.EDGE_CROSS_LAYER,
    }
    for trace in (trace for trace in figure.data if trace.type == "cone"):
        color = str(trace.colorscale[0][1])
        records.append(
            {
                "kind": kind_by_color[color],
                "color": color,
                "opacity": float(trace.opacity),
                "vectors": list(
                    zip(
                        trace.x,
                        trace.y,
                        trace.z,
                        trace.u,
                        trace.v,
                        trace.w,
                        strict=True,
                    )
                ),
            }
        )
    return records


def _topology_digest(state: pte.TopologyEditorState) -> str:
    payload = pte.to_unified_network_json(deepcopy(state))
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _assert_render_parity(state: pte.TopologyEditorState) -> None:
    before_digest = _topology_digest(state)
    expected_edges = _old_line_oracle(state)
    expected_directions = _old_direction_oracle(state)
    first = pte.build_topology_figure(state)
    second = pte.build_topology_figure(state)
    assert _batched_line_records(first) == expected_edges
    assert _batched_line_records(second) == expected_edges
    assert _figure_directions(first) == expected_directions
    assert _figure_directions(second) == expected_directions
    assert _topology_digest(state) == before_digest
    line_traces = [
        trace
        for trace in first.data
        if trace.type == "scatter3d" and trace.mode == "lines"
    ]
    assert len(line_traces) == sum(bool(expected_edges[kind]) for kind in EDGE_ORDER)
    assert len(line_traces) <= 3
    decoded_pairs = [
        (record["source"], record["target"], record["kind"])
        for kind in EDGE_ORDER
        for record in _batched_line_records(first)[kind]
    ]
    assert len(decoded_pairs) == len(set(decoded_pairs))
    assert len(decoded_pairs) == len(pte.visible_edges(state))


def test_relationship_matrix_matches_old_rendering_oracle() -> None:
    state, _ids = _relationship_state()
    _assert_render_parity(state)
    records = _batched_line_records(pte.build_topology_figure(state))
    pairs = {
        (record["source"], record["target"], kind)
        for kind, kind_records in records.items()
        for record in kind_records
    }
    node_kinds = pte.node_by_id(state)
    rendered_kind_pairs = {
        (
            pte.node_kind(node_kinds[source]),
            pte.node_kind(node_kinds[target]),
            edge_kind,
        )
        for source, target, edge_kind in pairs
    }
    assert {
        (pte.NODE_AGENT, pte.NODE_AGENT, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_AGENT, pte.NODE_GENERATOR, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_GENERATOR, pte.NODE_AGENT, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_GENERATOR, pte.NODE_GENERATOR, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_CLUSTER, pte.NODE_AGENT, pte.EDGE_CLUSTER_MEMBERSHIP),
        (pte.NODE_CLUSTER, pte.NODE_AGENT, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_AGENT, pte.NODE_CLUSTER, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_GENERATOR, pte.NODE_CLUSTER, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_CLUSTER, pte.NODE_GENERATOR, pte.EDGE_WITHIN_LAYER),
        (pte.NODE_AGENT, pte.NODE_AGENT, pte.EDGE_CROSS_LAYER),
        (pte.NODE_AGENT, pte.NODE_GENERATOR, pte.EDGE_CROSS_LAYER),
        (pte.NODE_GENERATOR, pte.NODE_AGENT, pte.EDGE_CROSS_LAYER),
        (pte.NODE_GENERATOR, pte.NODE_GENERATOR, pte.EDGE_CROSS_LAYER),
        (pte.NODE_CLUSTER, pte.NODE_AGENT, pte.EDGE_CROSS_LAYER),
        (pte.NODE_AGENT, pte.NODE_CLUSTER, pte.EDGE_CROSS_LAYER),
        (pte.NODE_GENERATOR, pte.NODE_CLUSTER, pte.EDGE_CROSS_LAYER),
        (pte.NODE_CLUSTER, pte.NODE_GENERATOR, pte.EDGE_CROSS_LAYER),
    }.issubset(rendered_kind_pairs)


def test_edge_traces_cannot_be_misread_as_node_selection() -> None:
    state, ids = _relationship_state()
    figure = pte.build_topology_figure(state)
    for trace in figure.data:
        if trace.type == "scatter3d" and trace.mode == "lines":
            assert trace.customdata is None
    assert pte.selected_node_ids_from_event(
        {"selection": {"points": [{"curve_number": 1}]}}
    ) == []
    assert pte.selected_node_ids_from_event(
        {"selection": {"points": [{"customdata": ids["a1"]}]}}
    ) == [ids["a1"]]


def test_empty_single_layer_hidden_endpoint_and_dense_views_match_oracle() -> None:
    empty = pte.build_empty_topology_state()
    _assert_render_parity(empty)

    single = pte.build_empty_topology_state()
    pte.add_layer(single)
    source = pte.add_node(single, kind=pte.NODE_AGENT, layer_id=1)
    target = pte.add_node(single, kind=pte.NODE_GENERATOR, layer_id=1)
    pte.add_directed_edge(single, source.id, target.id)
    pte.get_layer(single, 1).edges.append(
        pte.make_edge(source.id, "missing-endpoint", pte.EDGE_WITHIN_LAYER)
    )
    pte.touch_topology(single)
    _assert_render_parity(single)

    dense, _ids = _relationship_state()
    for _ in range(pte.DENSE_LAYER_NODE_THRESHOLD):
        pte.add_node(dense, kind=pte.NODE_AGENT, layer_id=1)
    _assert_render_parity(dense)
    dense_figure = pte.build_topology_figure(dense)
    for trace in dense_figure.data:
        if trace.type == "scatter3d" and trace.mode == "lines":
            assert float(trace.opacity) == 0.28
        if trace.type == "cone":
            assert float(trace.opacity) == 0.42


@pytest.mark.parametrize("membership_source", ["map", "edge", "combined"])
def test_membership_representations_and_overlapping_clusters_match_oracle(
    membership_source: str,
) -> None:
    state, ids = _relationship_state()
    layer = pte.get_layer(state, 1)
    membership_edges = [
        edge
        for edge in layer.edges
        if pte.edge_kind(edge) == pte.EDGE_CLUSTER_MEMBERSHIP
    ]
    membership_map = deepcopy(layer.cluster_membership)
    if membership_source == "map":
        layer.edges = [
            edge
            for edge in layer.edges
            if pte.edge_kind(edge) != pte.EDGE_CLUSTER_MEMBERSHIP
        ]
    elif membership_source == "edge":
        layer.cluster_membership = {}
    else:
        assert membership_edges and membership_map

    overlapping = pte.add_cluster(state, layer_id=1, agent_count=2)
    layer = pte.get_layer(state, 1)
    layer.cluster_membership.setdefault(overlapping.id, set()).add(ids["c1_child"])
    layer.edges.append(
        pte.make_edge(
            overlapping.id,
            ids["c1_child"],
            pte.EDGE_CLUSTER_MEMBERSHIP,
        )
    )
    pte.touch_topology(state)
    _assert_render_parity(state)
    pte.apply_cluster_visibility_across_layers(
        state,
        [ids["c1"], overlapping.id],
    )
    _assert_render_parity(state)


def _identity(state: pte.TopologyEditorState, _ids: dict[str, str]) -> pte.TopologyEditorState:
    return state


def _add_remove_edges(
    state: pte.TopologyEditorState,
    ids: dict[str, str],
) -> pte.TopologyEditorState:
    pte.add_directed_edge(state, ids["a2"], ids["g1"])
    _assert_render_parity(state)
    pte.remove_directed_edge(state, ids["a2"], ids["g1"])
    return state


def _add_remove_elements(
    state: pte.TopologyEditorState,
    _ids: dict[str, str],
) -> pte.TopologyEditorState:
    agent = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    generator = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=1)
    cluster = pte.add_cluster(state, layer_id=1, agent_count=2)
    _assert_render_parity(state)
    pte.batch_remove_nodes(state, [agent.id, generator.id, cluster.id])
    return state


def _collapse_cycle(
    state: pte.TopologyEditorState,
    ids: dict[str, str],
) -> pte.TopologyEditorState:
    pte.apply_cluster_visibility_across_layers(state, [ids["c1"], ids["c2"]])
    _assert_render_parity(state)
    pte.apply_cluster_visibility_across_layers(state, [])
    _assert_render_parity(state)
    pte.apply_cluster_visibility_across_layers(state, [ids["c1"]])
    return state


def _layer_visibility_cycle(
    state: pte.TopologyEditorState,
    _ids: dict[str, str],
) -> pte.TopologyEditorState:
    pte.set_visible_layers(state, {1})
    _assert_render_parity(state)
    pte.set_visible_layers(state, {1, 2})
    return state


def _node_hidden_cycle(
    state: pte.TopologyEditorState,
    ids: dict[str, str],
) -> pte.TopologyEditorState:
    node = pte.get_node(state, ids["a1"])
    node.hidden = True
    pte.touch_topology(state)
    _assert_render_parity(state)
    node.hidden = False
    pte.touch_topology(state)
    return state


def _layer_structure_cycle(
    state: pte.TopologyEditorState,
    _ids: dict[str, str],
) -> pte.TopologyEditorState:
    result = pte.duplicate_layers(state, [1])
    duplicate_id = int(result["layer_id_map"][1])
    _assert_render_parity(state)
    pte.swap_layer_contents(state, 1, duplicate_id)
    _assert_render_parity(state)
    pte.batch_remove_layers(state, [duplicate_id])
    pte.add_layer(state)
    return state


def _import_round_trip(
    state: pte.TopologyEditorState,
    _ids: dict[str, str],
) -> pte.TopologyEditorState:
    payload = pte.to_unified_network_json(deepcopy(state))
    restored = pte.from_unified_network_json(payload)
    restored.render_revision = state.render_revision
    return restored


def _hydrate_same_revision(
    state: pte.TopologyEditorState,
    _ids: dict[str, str],
) -> pte.TopologyEditorState:
    restored = pte.hydrate_topology_editor_state(deepcopy(state))
    assert restored is not None
    assert restored.render_revision == state.render_revision
    return restored


def _mutation_rollback(
    state: pte.TopologyEditorState,
    ids: dict[str, str],
) -> pte.TopologyEditorState:
    def restore(snapshot: pte.TopologyEditorState) -> None:
        state.__dict__.clear()
        state.__dict__.update(snapshot.__dict__)

    transaction = LazyRollbackTransaction(
        capture_payload=lambda: state,
        commit_action=lambda: None,
        restore_payload=restore,
    )
    transaction.begin()
    pte.add_directed_edge(state, ids["a2"], ids["g1"])
    transaction.rollback()
    return state


def _commit_rollback(
    state: pte.TopologyEditorState,
    ids: dict[str, str],
) -> pte.TopologyEditorState:
    def restore(snapshot: pte.TopologyEditorState) -> None:
        state.__dict__.clear()
        state.__dict__.update(snapshot.__dict__)

    transaction = LazyRollbackTransaction(
        capture_payload=lambda: state,
        commit_action=lambda: (_ for _ in ()).throw(RuntimeError("commit")),
        restore_payload=restore,
    )
    transaction.begin()
    pte.add_directed_edge(state, ids["a2"], ids["g1"])
    assert transaction.commit() is False
    return state


@pytest.mark.parametrize(
    ("operation", "mutator"),
    [
        ("identity", _identity),
        ("add_remove_edges", _add_remove_edges),
        ("add_remove_elements", _add_remove_elements),
        ("collapse_expand_collapse", _collapse_cycle),
        ("hide_show_layers", _layer_visibility_cycle),
        ("hide_show_node", _node_hidden_cycle),
        ("duplicate_swap_remove_add_layer", _layer_structure_cycle),
        ("import_round_trip", _import_round_trip),
        ("hydrate_same_revision", _hydrate_same_revision),
        ("mutation_rollback", _mutation_rollback),
        ("commit_rollback", _commit_rollback),
    ],
)
def test_render_never_reuses_stale_edges_after_supported_operations(
    operation: str,
    mutator: Callable[
        [pte.TopologyEditorState, dict[str, str]],
        pte.TopologyEditorState,
    ],
) -> None:
    state, ids = _relationship_state()
    pte.build_topology_figure(state)
    changed = mutator(state, ids)
    _assert_render_parity(changed)


def test_distinct_states_with_same_revision_remain_isolated() -> None:
    first, ids = _relationship_state()
    second = deepcopy(first)
    pte.remove_directed_edge(second, ids["a1"], ids["a2"])
    second.render_revision = first.render_revision
    first_records = _batched_line_records(pte.build_topology_figure(first))
    second_records = _batched_line_records(pte.build_topology_figure(second))
    assert first_records != second_records
    _assert_render_parity(first)
    _assert_render_parity(second)
