"""Operation-aware Plotly rendering for persisted consolidation lineage."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go

_COLOURS = ("#2E91E5", "#E15F99", "#1CA71C", "#FB0D0D", "#DA16FF", "#B68100", "#750D86", "#EB663B", "#511CFB", "#00A08B", "#FB00D1", "#B2828D", "#6C7C32", "#778AAE", "#862A16", "#A777F1", "#620042", "#1616A7", "#DA60CA", "#6C4516", "#0D2A63", "#AF0038")
_ORPHAN = "#64748B"
_OP_OFFSET = {"exact": 1, "semantic_embedding": 2, "llm": 3}
_OP_ALPHA = {"exact": .35, "semantic_embedding": .65, "llm": 1.0}
_OP_LABEL = {"exact": "Exact / regex", "semantic_embedding": "Qwen semantic", "llm": "LLM"}


class ConsolidationDendrogramError(ValueError):
    """The persisted lineage cannot be represented without ambiguity."""


@dataclass(frozen=True)
class ConsolidationDendrogramView:
    figure: go.Figure | None
    warnings: tuple[str, ...] = ()
    leaf_count: int = 0
    category_count: int = 0
    error_code: str = ""
    diagnostic: str = ""
    nodes: tuple[dict[str, Any], ...] = ()
    edges: tuple[dict[str, Any], ...] = ()


def build_consolidation_dendrogram_figure(measurement: Mapping[str, Any] | None, agent_type_id: str) -> ConsolidationDendrogramView:
    """Build a deterministic tree, validating authoritative lineage first."""
    if not isinstance(measurement, Mapping):
        return ConsolidationDendrogramView(None, ("The saved run does not contain a persisted measurement.",))
    type_id = str(agent_type_id or "").strip()
    if not type_id:
        raise ConsolidationDendrogramError("agent_type_id is required")
    tables = measurement.get("tables")
    if not isinstance(tables, Mapping):
        return ConsolidationDendrogramView(None, ("The saved measurement does not contain lineage tables.",))

    inventories = _rows(tables, "low_level_inventory_table")
    nodes = _rows(tables, "hierarchy_node_table")
    categories = _rows(tables, "high_level_category_table")
    signals = _rows(tables, "low_level_signal_table")
    memberships = _rows(tables, "inventory_membership_table")
    profiles = _rows(tables, "observation_profile_table")
    selected_inventory = _owned(inventories, type_id)
    selected_nodes = _owned(nodes, type_id)
    selected_categories = _owned(categories, type_id)
    selected_signals = _owned(signals, type_id)
    if not selected_inventory or not selected_nodes or not selected_categories:
        errors = sorted({str(row.get("semantic_error") or "").strip() for row in _owned(profiles, type_id) if row.get("profile_status") == "semantic_failure" and str(row.get("semantic_error") or "").strip()})
        note = "High-level consolidation failed for this Agent type: " + "; ".join(errors)[:512] if errors else "No complete hierarchical-consolidation lineage is available for this Agent type."
        return ConsolidationDendrogramView(None, (note,))

    inventory_by_id = _unique(selected_inventory, "inventory_id")
    node_by_id = _unique(selected_nodes, "node_id")
    category_by_id = _unique(selected_categories, "highlevel_id")
    signal_by_id = _unique(selected_signals, "signal_id") if selected_signals else {}
    inventory_for_signal = _membership_map(memberships, type_id, inventory_by_id)
    signals_by_inventory: dict[str, set[str]] = defaultdict(set)
    for signal_id, inventory_id in inventory_for_signal.items():
        signals_by_inventory[inventory_id].add(signal_id)
    flags = {bool(str(row.get("operation_kind") or "")) for row in node_by_id.values()}
    if len(flags) > 1:
        raise ConsolidationDendrogramError("operation-aware and implicit hierarchy nodes cannot be mixed")
    operation_aware = flags == {True}

    child_nodes: dict[str, tuple[str, ...]] = {}
    direct_inventory: dict[str, tuple[str, ...]] = {}
    direct_signals: dict[str, tuple[str, ...]] = {}
    parent_for_node: dict[str, str] = {}
    inventory_owners = _owners(inventories, "inventory_id")
    node_owners = _owners(nodes, "node_id")
    signal_owners = _owners(signals, "signal_id")
    for node_id, node in node_by_id.items():
        source_nodes = _ids(node.get("source_node_ids"))
        source_signals = _ids(node.get("source_signal_ids"))
        inventory_ids = _ids(node.get("inventory_ids"))
        _assert_refs(inventory_ids, inventory_by_id, inventory_owners, type_id, "inventory", node_id)
        _assert_refs(source_nodes, node_by_id, node_owners, type_id, "hierarchy node", node_id)
        _assert_refs(source_signals, signal_by_id, signal_owners, type_id, "atomic signal", node_id)
        for child_id in source_nodes:
            previous = parent_for_node.setdefault(child_id, node_id)
            if previous != node_id:
                raise ConsolidationDendrogramError(f"hierarchy node {child_id!r} has multiple parents")
        child_union: set[str] = set()
        for child_id in source_nodes:
            coverage = set(_ids(node_by_id[child_id].get("inventory_ids")))
            if child_union.intersection(coverage):
                raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has overlapping child coverage")
            child_union.update(coverage)
        actual = set(inventory_ids)
        if not child_union.issubset(actual):
            raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has child coverage outside its inventory")
        if operation_aware:
            _validate_operation(node_id, node, source_nodes, source_signals)
            signal_inventory = {inventory_for_signal.get(item) for item in source_signals}
            if None in signal_inventory:
                raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has an unmapped atomic signal")
            if child_union.union(str(item) for item in signal_inventory) != actual:
                raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has inconsistent inventory coverage")
            direct_inventory[node_id] = ()
            direct_signals[node_id] = source_signals
        else:
            remainder = actual - child_union
            if not source_nodes and not remainder:
                raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has no lineage inputs")
            # Legitimate mixed nodes use child nodes plus this direct remainder.
            direct_inventory[node_id] = tuple(sorted(remainder))
            direct_signals[node_id] = ()
        child_nodes[node_id] = source_nodes

    depths = _depths(child_nodes)
    roots = sorted((item for item in node_by_id if item not in parent_for_node), key=lambda item: _node_key(node_by_id[item]))
    if not roots:
        raise ConsolidationDendrogramError("the consolidation lineage has no roots")
    category_for_root, root_for_category = _match_categories(category_by_id, node_by_id, roots)
    missing = sorted(set(category_by_id) - set(root_for_category))
    if missing:
        raise ConsolidationDendrogramError("final categories are missing required declared hierarchy roots: " + ", ".join(missing))
    category_inventory = [item for row in category_by_id.values() for item in _ids(row.get("supporting_inventory_ids"))]
    if len(category_inventory) != len(set(category_inventory)) or set(category_inventory) != set(inventory_by_id):
        raise ConsolidationDendrogramError("final categories do not cover inventory exactly once")

    warnings: list[str] = []
    unmatched = [item for item in roots if item not in category_for_root]
    if unmatched:
        warnings.append(f"{len(unmatched)} lineage root(s) do not resolve to a final category and are shown in grey.")
    ordered_roots = sorted(roots, key=lambda item: (item not in category_for_root, _category_key(category_for_root.get(item, node_by_id[item]))))
    signal_leaves = bool(signal_by_id and inventory_for_signal)
    leaves_for_inventory = {inventory_id: tuple(sorted(signals_by_inventory[inventory_id])) if signal_leaves else (inventory_id,) for inventory_id in inventory_by_id}
    if signal_leaves and {item for group in leaves_for_inventory.values() for item in group} != set(signal_by_id):
        raise ConsolidationDendrogramError("atomic-signal membership does not exactly cover the selected Agent type")

    leaves_by_node: dict[str, tuple[str, ...]] = {}
    descendant_signals: dict[str, set[str]] = {}
    def collect(node_id: str) -> tuple[str, ...]:
        if node_id in leaves_by_node:
            return leaves_by_node[node_id]
        values: list[str] = []
        for child_id in sorted(child_nodes[node_id], key=lambda item: _node_key(node_by_id[item])):
            values.extend(collect(child_id))
        values.extend(direct_signals[node_id])
        for inventory_id in sorted(direct_inventory[node_id], key=lambda item: _inventory_key(inventory_by_id[item])):
            values.extend(leaves_for_inventory[inventory_id])
        if len(values) != len(set(values)):
            raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} assigns a leaf more than once")
        leaves_by_node[node_id] = tuple(values)
        descendant_signals[node_id] = set(values) if signal_leaves else {signal for inventory_id in _ids(node_by_id[node_id].get("inventory_ids")) for signal in signals_by_inventory[inventory_id]}
        return leaves_by_node[node_id]

    ordered_leaves = [leaf for root in ordered_roots for leaf in collect(root)]
    if len(ordered_leaves) != len(set(ordered_leaves)):
        raise ConsolidationDendrogramError("the consolidation lineage assigns a leaf to multiple roots")
    x_leaf = {item: float(index) for index, item in enumerate(ordered_leaves)}
    x_node = {node_id: sum(x_leaf[item] for item in collect(node_id)) / len(collect(node_id)) for node_id in node_by_id}
    y_node = {node_id: _operation_y(node) if operation_aware else float(depths[node_id]) for node_id, node in node_by_id.items()}
    for parent_id, children in child_nodes.items():
        if any(y_node[child] >= y_node[parent_id] for child in children):
            raise ConsolidationDendrogramError(f"hierarchy node {parent_id!r} violates operation order")

    figure = go.Figure()
    for root_index, root_id in enumerate(ordered_roots):
        colour = _COLOURS[root_index % len(_COLOURS)] if root_id in category_for_root else _ORPHAN
        branch = _descendants(root_id, child_nodes)
        segments: dict[str, tuple[list[float | None], list[float | None]]] = defaultdict(lambda: ([], []))
        for parent_id in branch:
            operation = str(node_by_id[parent_id].get("operation_kind") or "llm")
            xs, ys = segments[operation]
            points = [(x_node[item], y_node[item]) for item in child_nodes[parent_id]]
            points.extend((x_leaf[item], 0.) for item in direct_signals[parent_id])
            for inventory_id in direct_inventory[parent_id]:
                points.extend((x_leaf[item], 0.) for item in leaves_for_inventory[inventory_id])
            for x, y in points:
                xs.extend((x, x, None)); ys.extend((y, y_node[parent_id], None))
            if len(points) > 1:
                xs.extend((min(x for x, _ in points), max(x for x, _ in points), None)); ys.extend((y_node[parent_id], y_node[parent_id], None))
        category = category_for_root.get(root_id)
        legend = _abbrev(str((category or {}).get("highlevel_label") or (category or {}).get("label") or "Other grouped themes"))
        first = True
        for operation in ("exact", "semantic_embedding", "llm"):
            xs, ys = segments.get(operation, ([], []))
            if xs:
                figure.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line={"color": _rgba(colour, _OP_ALPHA[operation]), "width": 2}, hoverinfo="skip", name=legend, legendgroup=root_id, showlegend=first))
                first = False
        mx: list[float] = []; my: list[float] = []; text: list[str] = []; symbols: list[str] = []; sizes: list[int] = []
        for node_id in branch:
            node = node_by_id[node_id]; root = node_id == root_id
            retained = str(node.get("operation_status") or "combined") == "retained"
            mx.append(x_node[node_id]); my.append(y_node[node_id]); sizes.append(10 if root else 7)
            symbols.append(("diamond-open" if retained else "diamond") if root else ("circle-open" if retained else "circle"))
            observations = {str(signal_by_id[item].get("observation_id") or "") for item in descendant_signals[node_id] if item in signal_by_id and str(signal_by_id[item].get("observation_id") or "")}
            text.append(_node_hover(node, category if root else None, y_node[node_id], len(_ids(node.get("inventory_ids"))), len(observations), len(child_nodes[node_id]) + len(direct_signals[node_id]) + len(direct_inventory[node_id])))
        for leaf in collect(root_id):
            mx.append(x_leaf[leaf]); my.append(0.); symbols.append("circle"); sizes.append(5)
            text.append(_signal_hover(signal_by_id[leaf]) if signal_leaves else _inventory_hover(inventory_by_id[leaf]))
        figure.add_trace(go.Scattergl(x=mx, y=my, mode="markers", marker={"color": colour, "size": sizes, "symbol": symbols, "line": {"color": colour, "width": 1.2}}, text=text, hovertemplate="%{text}<extra></extra>", legendgroup=root_id, showlegend=False))

    ticks = _sample(ordered_leaves)
    tick_text = [_abbrev(str((signal_by_id[item].get("low_level_label") if signal_leaves else inventory_by_id[item].get("label")) or item)) for item in ticks]
    figure.update_layout(height=680, margin={"l": 70, "r": 30, "t": 85, "b": 155}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="closest", dragmode="pan", legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": .01, "title": {"text": "Broad themes"}, "font": {"size": 10}}, xaxis={"range": [-.75, max(float(len(ordered_leaves)) - .25, .75)], "tickmode": "array", "tickvals": [x_leaf[item] for item in ticks], "ticktext": tick_text, "tickangle": -65, "tickfont": {"size": 9}, "showgrid": False, "zeroline": False, "title": {"text": "Atomic signals" if signal_leaves else "Detailed themes"}, "fixedrange": False}, yaxis={"range": [-.15, max(y_node.values(), default=1.) + .35], "tickmode": "linear", "dtick": 1, "title": {"text": "Operation row" if operation_aware else "Grouping stage"}, "gridcolor": "rgba(148,163,184,0.28)", "zeroline": True, "zerolinecolor": "rgba(148,163,184,0.45)", "fixedrange": False})
    # Expose the same validated layout used above for offline reconstruction.
    # Export consumers replace internal IDs with compact local graph references.
    export_nodes: list[dict[str, Any]] = []
    export_edges: list[dict[str, Any]] = []
    for root_index, root_id in enumerate(ordered_roots):
        colour = _COLOURS[root_index % len(_COLOURS)] if root_id in category_for_root else _ORPHAN
        for node_id in _descendants(root_id, child_nodes):
            node = node_by_id[node_id]
            export_nodes.append({"node_id": node_id, "node_kind": "group", "label": node.get("label"), "definition": node.get("definition"), "operation_kind": node.get("operation_kind"), "operation_status": node.get("operation_status"), "pyramid_level": node.get("pyramid_level"), "x": x_node[node_id], "y": y_node[node_id], "colour": colour, "is_root": node_id == root_id, "support_count": len(descendant_signals[node_id])})
            children = list(child_nodes[node_id]) + list(direct_signals[node_id])
            for inventory_id in direct_inventory[node_id]:
                children.extend(leaves_for_inventory[inventory_id])
            operation = str(node.get("operation_kind") or "llm")
            export_edges.extend({"parent": node_id, "child": child, "operation_kind": operation, "opacity": _OP_ALPHA[operation]} for child in children)
        for leaf in collect(root_id):
            raw = signal_by_id[leaf] if signal_leaves else inventory_by_id[leaf]
            export_nodes.append({"node_id": leaf, "node_kind": "signal" if signal_leaves else "inventory", "label": raw.get("low_level_label") or raw.get("label"), "x": x_leaf[leaf], "y": 0., "colour": colour, "is_root": False, "support_count": 1 if signal_leaves else raw.get("support_count")})
    return ConsolidationDendrogramView(figure, tuple(warnings), len(ordered_leaves), len(category_by_id), nodes=tuple(export_nodes), edges=tuple(export_edges))


def build_consolidation_dendrogram_outcome(measurement: Mapping[str, Any] | None, agent_type_id: str) -> ConsolidationDendrogramView:
    """Return a cacheable result even when validation fails."""
    try:
        return build_consolidation_dendrogram_figure(measurement, agent_type_id)
    except ConsolidationDendrogramError as exc:
        return ConsolidationDendrogramView(None, ("The saved theme lineage failed validation and cannot be shown safely.",), error_code="lineage_validation_failed", diagnostic=str(exc))


def _validate_operation(node_id: str, node: Mapping[str, Any], sources: Sequence[str], signals: Sequence[str]) -> None:
    kind = str(node.get("operation_kind") or ""); status = str(node.get("operation_status") or ""); level = node.get("pyramid_level")
    if kind not in _OP_OFFSET or status not in {"combined", "retained"} or isinstance(level, bool) or not isinstance(level, int) or level < 1:
        raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has invalid operation provenance")
    if kind == "exact" and level == 1:
        # Initial exact nodes represent one detailed-theme identity and may
        # legitimately fan out to many occurrences of that same identity.
        if not signals or sources or status != "retained": raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has invalid initial exact sources")
    elif signals:
        raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has atomic sources outside initial exact")
    else:
        count = len(sources)
        if count < 1 or (status == "retained") != (count == 1):
            raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has inconsistent operation status")
    semantic = node.get("semantic_threshold") is not None or node.get("semantic_minimum_similarity") is not None
    if kind == "semantic_embedding" and status == "combined":
        if not semantic or float(node["semantic_minimum_similarity"]) < float(node["semantic_threshold"]): raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has invalid semantic similarity")
    elif semantic: raise ConsolidationDendrogramError(f"hierarchy node {node_id!r} has inapplicable semantic similarity")


def _operation_y(node: Mapping[str, Any]) -> float: return float((int(node["pyramid_level"]) - 1) * 3 + _OP_OFFSET[str(node["operation_kind"])])
def _rows(tables: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    raw = tables.get(name, []) or []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)): raise ConsolidationDendrogramError(f"{name} must be a row list")
    if any(not isinstance(row, Mapping) for row in raw): raise ConsolidationDendrogramError(f"{name} must contain objects")
    return [dict(row) for row in raw]
def _owned(rows: Sequence[Mapping[str, Any]], type_id: str) -> list[dict[str, Any]]: return [dict(row) for row in rows if str(row.get("agent_type_id") or "") == type_id]
def _unique(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    output = {}
    for row in rows:
        identity = str(row.get(field) or "").strip()
        if not identity or identity in output: raise ConsolidationDendrogramError(f"duplicate or missing {field} {identity!r}")
        output[identity] = dict(row)
    return output
def _owners(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, set[str]]:
    output: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get(field) and row.get("agent_type_id"): output[str(row[field])].add(str(row["agent_type_id"]))
    return dict(output)
def _ids(value: Any) -> tuple[str, ...]:
    if value is None: return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)): raise ConsolidationDendrogramError("lineage references must be lists")
    items = tuple(str(item or "").strip() for item in value)
    if not all(items) or len(items) != len(set(items)): raise ConsolidationDendrogramError("lineage references must be unique non-empty IDs")
    return tuple(sorted(items))
def _assert_refs(refs: Sequence[str], selected: Mapping[str, Any], owners: Mapping[str, set[str]], type_id: str, label: str, source: str) -> None:
    for ref in refs:
        if ref in selected: continue
        if ref in owners and type_id not in owners[ref]: raise ConsolidationDendrogramError(f"{source!r} references {label} {ref!r} from another Agent type")
        raise ConsolidationDendrogramError(f"{source!r} references missing {label} {ref!r}")
def _membership_map(rows: Sequence[Mapping[str, Any]], type_id: str, inventories: Mapping[str, Any]) -> dict[str, str]:
    output = {}
    for row in rows:
        if str(row.get("agent_type_id") or type_id) != type_id: continue
        signal = str(row.get("signal_id") or ""); inventory = str(row.get("inventory_id") or "")
        if not signal or inventory not in inventories: continue
        if signal in output and output[signal] != inventory: raise ConsolidationDendrogramError(f"atomic signal {signal!r} has multiple inventory memberships")
        output[signal] = inventory
    return output
def _depths(children: Mapping[str, Sequence[str]]) -> dict[str, int]:
    output = {}; visiting = set()
    def visit(node: str) -> int:
        if node in output: return output[node]
        if node in visiting: raise ConsolidationDendrogramError("the consolidation lineage contains a cycle")
        visiting.add(node); output[node] = 1 if not children[node] else 1 + max(visit(item) for item in children[node]); visiting.remove(node); return output[node]
    for node in sorted(children): visit(node)
    return output
def _match_categories(categories: Mapping[str, Mapping[str, Any]], nodes: Mapping[str, Mapping[str, Any]], roots: Sequence[str]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    root_set = set(roots); by_root = {}; by_category = {}
    for category_id, category in sorted(categories.items(), key=lambda item: _category_key(item[1])):
        declared = _ids(category.get("source_node_ids"))
        if len(declared) != 1 or declared[0] not in root_set: continue
        root = declared[0]
        if set(_ids(nodes[root].get("inventory_ids"))) != set(_ids(category.get("supporting_inventory_ids"))): raise ConsolidationDendrogramError(f"final category {category_id!r} disagrees with its declared root")
        if root in by_root: raise ConsolidationDendrogramError(f"hierarchy root {root!r} resolves to multiple final categories")
        by_root[root] = dict(category); by_category[category_id] = root
    return by_root, by_category
def _descendants(root: str, children: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    output = []
    def add(node: str) -> None:
        output.append(node)
        for item in children[node]: add(item)
    add(root); return tuple(output)
def _inventory_key(row: Mapping[str, Any]) -> tuple[str, str]: return (str(row.get("label") or "").casefold(), str(row.get("inventory_id") or ""))
def _node_key(row: Mapping[str, Any]) -> tuple[str, str]: return (str(row.get("label") or "").casefold(), str(row.get("node_id") or ""))
def _category_key(row: Mapping[str, Any]) -> tuple[str, str]: return (str(row.get("highlevel_label") or row.get("label") or "").casefold(), str(row.get("highlevel_id") or row.get("node_id") or ""))
def _abbrev(value: str) -> str:
    text = " ".join(value.split()); return text if len(text) <= 34 else text[:33].rstrip() + "…"
def _sample(items: Sequence[str]) -> tuple[str, ...]:
    if len(items) <= 40: return tuple(items)
    return tuple(items[round(index * (len(items) - 1) / 39)] for index in range(40))
def _escape(value: Any) -> str: return str(value or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def _node_hover(node: Mapping[str, Any], category: Mapping[str, Any] | None, row: float, themes: int, responses: int, direct: int) -> str:
    node_label = _escape(node.get("label")); node_definition = _escape(node.get("definition")); parts = [f"<b>{node_label}</b>"]
    if category:
        category_label = _escape(category.get("highlevel_label") or category.get("label")); category_definition = _escape(category.get("definition"))
        if category_label != node_label: parts.append(f"Category: {category_label}")
        if category_definition and category_definition != node_definition: parts.append(f"Category definition: {category_definition}")
    kind = str(node.get("operation_kind") or "")
    if kind: parts.append(f"Operation: {_OP_LABEL[kind]} ({_escape(node.get('operation_status'))})")
    parts.extend((f"Operation row: {int(row) if row.is_integer() else row}", f"Detailed themes: {themes}", f"Signal occurrences: {_escape(node.get('support_count'))}", f"Responses: {responses}", f"Direct inputs: {direct}"))
    if kind == "semantic_embedding" and node.get("operation_status") == "combined": parts.extend((f"Complete-link minimum similarity: {float(node['semantic_minimum_similarity']):.3f}", f"Semantic threshold: {float(node['semantic_threshold']):.2f}"))
    if node_definition: parts.append(f"Node definition: {node_definition}")
    return "<br>".join(parts)
def _inventory_hover(row: Mapping[str, Any]) -> str: return f"<b>{_escape(row.get('label'))}</b><br>Theme occurrences: {_escape(row.get('support_count'))}<br>Responses: {_escape(row.get('observation_count'))}"
def _signal_hover(row: Mapping[str, Any]) -> str: return f"<b>{_escape(row.get('low_level_label') or row.get('label'))}</b><br>Atomic signal<br>Response: {_escape(row.get('observation_id'))}"
def _rgba(colour: str, alpha: float) -> str:
    value = colour.lstrip("#"); return f"rgba({int(value[:2],16)},{int(value[2:4],16)},{int(value[4:6],16)},{alpha:.2f})"

__all__ = ["ConsolidationDendrogramError", "ConsolidationDendrogramView", "build_consolidation_dendrogram_figure", "build_consolidation_dendrogram_outcome"]
