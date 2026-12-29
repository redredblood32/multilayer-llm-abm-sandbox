"""Build compact Mermaid sequence views from Plotly topology editor state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil
import re
from typing import Any, Literal

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte


_MERMAID_TEXT_PATTERN = re.compile(r"[^A-Za-z0-9 ,\-]+")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_MAX_ALIAS_ELEMENTS = 3
_MAX_MESSAGE_LENGTH = 120
DEFAULT_MERMAID_MESSAGE_BUDGET = 50
MermaidScope = Literal["auto", "layer_pair", "cluster_pair", "element"]
MermaidAbstraction = Literal["exact", "cluster", "layer"]


@dataclass(frozen=True)
class MermaidRenderRequest:
    """Diagram-only filters and pagination for one Mermaid projection."""

    scope: MermaidScope = "auto"
    layer_pair: tuple[int, int] | None = None
    owner_pair: tuple[str, str] | None = None
    element_id: str = ""
    page: int = 1
    message_budget: int = DEFAULT_MERMAID_MESSAGE_BUDGET

    def __post_init__(self) -> None:
        if self.scope not in {"auto", "layer_pair", "cluster_pair", "element"}:
            raise ValueError(f"Unsupported Mermaid scope: {self.scope!r}")
        if int(self.page) < 1:
            raise ValueError("Mermaid page numbers start at 1.")
        if int(self.message_budget) < 1:
            raise ValueError("Mermaid message budget must be at least 1.")


@dataclass(frozen=True)
class MermaidRenderResult:
    """Immutable Mermaid source plus observable abstraction statistics."""

    source: str
    scope: MermaidScope
    abstraction_level: MermaidAbstraction
    total_edge_count: int
    represented_edge_count: int
    displayed_edge_count: int
    total_message_count: int
    displayed_message_count: int
    page: int
    page_count: int


@dataclass(frozen=True)
class _EdgeRecord:
    source_id: str
    target_id: str
    source_layer_id: int
    target_layer_id: int
    source_owner_id: str
    target_owner_id: str
    reasoning: str


@dataclass(frozen=True)
class _TopologyContext:
    layers: tuple[pte.layer_container, ...]
    layer_by_id: dict[int, pte.layer_container]
    node_lookup: dict[str, pte.StreamlitFlowNode]
    owner_by_node_id: dict[str, str]
    edge_records: tuple[_EdgeRecord, ...]


def _clean_mermaid_text(value: Any) -> str:
    text = _MERMAID_TEXT_PATTERN.sub(" ", str(value or ""))
    return _WHITESPACE_PATTERN.sub(" ", text).strip(" ,- ")


def _mermaid_text(value: Any, *, fallback: str) -> str:
    text = _clean_mermaid_text(value)
    if not text or text.casefold() == "end":
        text = _clean_mermaid_text(fallback)
    if not text or text.casefold() == "end":
        text = "Item"
    return text


def _short_message(value: Any, *, fallback: str) -> str:
    message = _mermaid_text(value, fallback=fallback)
    if len(message) <= _MAX_MESSAGE_LENGTH:
        return message
    shortened = message[:_MAX_MESSAGE_LENGTH].rsplit(" ", 1)[0].strip(" ,- ")
    return shortened or fallback


def _participant_id(layer_id: int) -> str:
    return f"L{int(layer_id)}"


def _source_layers(state: pte.TopologyEditorState) -> list[pte.layer_container]:
    return [
        layer
        for layer in sorted(state.layer_, key=lambda item: int(item.layer_id))
        if str(layer.layer_kind or "").strip() != "cross_layer_synthetic"
    ]


def _structural_child_ids(layer: pte.layer_container) -> set[str]:
    child_ids = {
        str(child_id)
        for members in dict(layer.cluster_membership or {}).values()
        for child_id in set(members or set())
    }
    child_ids.update(
        str(edge.target)
        for edge in layer.edges
        if pte.edge_kind(edge) == pte.EDGE_CLUSTER_MEMBERSHIP
    )
    return child_ids


def _top_level_nodes(layer: pte.layer_container) -> list[pte.StreamlitFlowNode]:
    child_ids = _structural_child_ids(layer)
    return [node for node in layer.nodes if str(node.id) not in child_ids]


def _participant_alias(
    layer: pte.layer_container,
    top_level_nodes: list[pte.StreamlitFlowNode],
) -> str:
    layer_label = _mermaid_text(
        pte.layer_display_label(layer),
        fallback=f"Layer {int(layer.layer_id)}",
    )
    element_labels: list[str] = []
    for node in top_level_nodes:
        label = _mermaid_text(pte.node_label(node), fallback=str(node.id))
        if label not in element_labels:
            element_labels.append(label)

    if not element_labels:
        elements = "No elements"
    elif len(element_labels) <= _MAX_ALIAS_ELEMENTS:
        elements = ", ".join(element_labels)
    else:
        hidden_count = len(element_labels) - _MAX_ALIAS_ELEMENTS
        elements = (
            f"{', '.join(element_labels[:_MAX_ALIAS_ELEMENTS])}, "
            f"and {hidden_count} more"
        )
    return f"{layer_label} - {elements}"


def _owner_map(
    layers: list[pte.layer_container],
    node_lookup: dict[str, pte.StreamlitFlowNode],
) -> dict[str, str]:
    owners = {node_id: node_id for node_id in node_lookup}
    for layer in layers:
        membership = {
            str(cluster_id): {str(child_id) for child_id in child_ids}
            for cluster_id, child_ids in dict(layer.cluster_membership or {}).items()
        }
        for edge in layer.edges:
            if pte.edge_kind(edge) == pte.EDGE_CLUSTER_MEMBERSHIP:
                membership.setdefault(str(edge.source), set()).add(str(edge.target))
        for cluster_id, child_ids in membership.items():
            if cluster_id not in node_lookup:
                continue
            for child_id in child_ids:
                if child_id in node_lookup:
                    owners[child_id] = cluster_id
    return owners


def _build_context(state: pte.TopologyEditorState) -> _TopologyContext:
    if not isinstance(state, pte.TopologyEditorState):
        raise TypeError("Mermaid rendering requires a TopologyEditorState.")

    layers = _source_layers(state)
    node_lookup = {
        str(node.id): node
        for layer in layers
        for node in layer.nodes
        if str(node.id)
    }
    owner_by_node_id = _owner_map(layers, node_lookup)
    layer_ids = {int(layer.layer_id) for layer in layers}
    records: list[_EdgeRecord] = []
    record_index_by_pair: dict[tuple[str, str], int] = {}
    ordered_edge_layers = [*layers]
    ordered_edge_layers.extend(
        layer
        for layer in state.layer_
        if str(layer.layer_kind or "").strip() == "cross_layer_synthetic"
    )
    for layer in ordered_edge_layers:
        for edge in layer.edges:
            if pte.edge_kind(edge) == pte.EDGE_CLUSTER_MEMBERSHIP:
                continue
            source_id = str(edge.source)
            target_id = str(edge.target)
            source = node_lookup.get(source_id)
            target = node_lookup.get(target_id)
            if source is None or target is None:
                continue
            source_layer_id = pte.node_layer_id(source)
            target_layer_id = pte.node_layer_id(target)
            if source_layer_id not in layer_ids or target_layer_id not in layer_ids:
                continue
            metadata = dict(
                layer.edge_metadata.get(f"{source_id}->{target_id}", {}) or {}
            )
            reasoning = str(metadata.get("reasoning", "") or "").strip()
            pair = (source_id, target_id)
            existing_index = record_index_by_pair.get(pair)
            if existing_index is not None:
                existing = records[existing_index]
                if reasoning and not existing.reasoning:
                    records[existing_index] = replace(existing, reasoning=reasoning)
                continue
            record_index_by_pair[pair] = len(records)
            records.append(
                _EdgeRecord(
                    source_id=source_id,
                    target_id=target_id,
                    source_layer_id=source_layer_id,
                    target_layer_id=target_layer_id,
                    source_owner_id=owner_by_node_id.get(source_id, source_id),
                    target_owner_id=owner_by_node_id.get(target_id, target_id),
                    reasoning=reasoning,
                )
            )

    return _TopologyContext(
        layers=tuple(layers),
        layer_by_id={int(layer.layer_id): layer for layer in layers},
        node_lookup=node_lookup,
        owner_by_node_id=owner_by_node_id,
        edge_records=tuple(records),
    )


def _unordered_pair_matches(
    left: str | int,
    right: str | int,
    selected: tuple[str | int, str | int] | None,
) -> bool:
    if selected is None:
        return False
    first, second = selected
    if first == second:
        return left == first and right == second
    return (left == first and right == second) or (left == second and right == first)


def topology_sequence_layer_pairs(
    state: pte.TopologyEditorState,
) -> tuple[tuple[int, int], ...]:
    """Return connected layer pairs in deterministic first-edge order."""
    context = _build_context(state)
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for edge in context.edge_records:
        pair = tuple(sorted((edge.source_layer_id, edge.target_layer_id)))
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return tuple(pairs)


def topology_sequence_owner_pairs(
    state: pte.TopologyEditorState,
    layer_pair: tuple[int, int] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return connected top-level owner pairs for an optional layer pair."""
    context = _build_context(state)
    owner_rank = {
        str(node.id): rank
        for rank, node in enumerate(
            node
            for layer in context.layers
            for node in _top_level_nodes(layer)
        )
    }
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for edge in context.edge_records:
        if layer_pair is not None and not _unordered_pair_matches(
            edge.source_layer_id,
            edge.target_layer_id,
            layer_pair,
        ):
            continue
        source_owner = edge.source_owner_id
        target_owner = edge.target_owner_id
        if owner_rank.get(source_owner, 10**9) <= owner_rank.get(target_owner, 10**9):
            pair = (source_owner, target_owner)
        else:
            pair = (target_owner, source_owner)
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return tuple(pairs)


def topology_sequence_element_ids(
    state: pte.TopologyEditorState,
) -> tuple[str, ...]:
    """Return signaling endpoints in deterministic first-edge order."""
    context = _build_context(state)
    element_ids: list[str] = []
    seen: set[str] = set()
    for edge in context.edge_records:
        for element_id in (edge.source_id, edge.target_id):
            if element_id not in seen:
                seen.add(element_id)
                element_ids.append(element_id)
    return tuple(element_ids)


def _filter_records(
    records: tuple[_EdgeRecord, ...],
    request: MermaidRenderRequest,
) -> tuple[_EdgeRecord, ...]:
    if request.scope == "auto":
        return records
    if request.scope == "layer_pair":
        return tuple(
            edge
            for edge in records
            if _unordered_pair_matches(
                edge.source_layer_id,
                edge.target_layer_id,
                request.layer_pair,
            )
        )
    if request.scope == "cluster_pair":
        return tuple(
            edge
            for edge in records
            if _unordered_pair_matches(
                edge.source_owner_id,
                edge.target_owner_id,
                request.owner_pair,
            )
            and (
                request.layer_pair is None
                or _unordered_pair_matches(
                    edge.source_layer_id,
                    edge.target_layer_id,
                    request.layer_pair,
                )
            )
        )
    selected = str(request.element_id or "")
    return tuple(
        edge
        for edge in records
        if selected and selected in {edge.source_id, edge.target_id}
    )


def _group_records(
    records: tuple[_EdgeRecord, ...],
    abstraction: MermaidAbstraction,
) -> tuple[tuple[_EdgeRecord, ...], ...]:
    if abstraction == "exact":
        return tuple((edge,) for edge in records)
    grouped: dict[tuple[Any, ...], list[_EdgeRecord]] = {}
    for edge in records:
        if abstraction == "cluster":
            key = (
                edge.source_layer_id,
                edge.target_layer_id,
                edge.source_owner_id,
                edge.target_owner_id,
            )
        else:
            key = (edge.source_layer_id, edge.target_layer_id)
        grouped.setdefault(key, []).append(edge)
    return tuple(tuple(group) for group in grouped.values())


def _node_label(context: _TopologyContext, node_id: str) -> str:
    node = context.node_lookup.get(str(node_id))
    if node is None:
        return _mermaid_text(node_id, fallback="Element")
    return _mermaid_text(pte.node_label(node), fallback=str(node.id))


def _layer_label(context: _TopologyContext, layer_id: int) -> str:
    layer = context.layer_by_id.get(int(layer_id))
    if layer is None:
        return f"Layer {int(layer_id)}"
    return _mermaid_text(
        pte.layer_display_label(layer),
        fallback=f"Layer {int(layer_id)}",
    )


def _exact_message(context: _TopologyContext, edge: _EdgeRecord) -> str:
    source_label = _node_label(context, edge.source_id)
    target_label = _node_label(context, edge.target_id)
    message = _short_message(
        edge.reasoning,
        fallback=f"{source_label} to {target_label}",
    )
    if edge.source_layer_id == edge.target_layer_id:
        return f"Internal - {message}"
    return message


def _aggregate_message(
    context: _TopologyContext,
    group: tuple[_EdgeRecord, ...],
    abstraction: MermaidAbstraction,
) -> str:
    if len(group) == 1:
        return _exact_message(context, group[0])
    first = group[0]
    count = f"{len(group):,}"
    if abstraction == "cluster":
        source_label = _node_label(context, first.source_owner_id)
        target_label = _node_label(context, first.target_owner_id)
    else:
        source_label = _layer_label(context, first.source_layer_id)
        target_label = _layer_label(context, first.target_layer_id)

    if (
        first.source_layer_id == first.target_layer_id
        and source_label == target_label
    ):
        message = f"{count} authored connections within {source_label}"
    else:
        message = (
            f"{count} authored connections - {source_label} to {target_label}"
        )
    message = _short_message(message, fallback=f"{count} authored connections")
    if first.source_layer_id == first.target_layer_id:
        return f"Internal - {message}"
    return message


def render_topology_sequence_mermaid(
    state: pte.TopologyEditorState,
    request: MermaidRenderRequest | None = None,
) -> MermaidRenderResult:
    """Build one bounded Mermaid page without mutating topology state."""
    request = request or MermaidRenderRequest()
    context = _build_context(state)
    filtered_records = _filter_records(context.edge_records, request)
    budget = int(request.message_budget)

    if request.scope in {"cluster_pair", "element"}:
        abstraction: MermaidAbstraction = "exact"
        groups = _group_records(filtered_records, abstraction)
    elif request.scope == "layer_pair":
        abstraction = "cluster"
        groups = _group_records(filtered_records, abstraction)
    elif len(filtered_records) <= budget:
        abstraction = "exact"
        groups = _group_records(filtered_records, abstraction)
    else:
        cluster_groups = _group_records(filtered_records, "cluster")
        if len(cluster_groups) <= budget:
            abstraction = "cluster"
            groups = cluster_groups
        else:
            abstraction = "layer"
            groups = _group_records(filtered_records, abstraction)

    page_count = max(1, ceil(len(groups) / budget))
    page = min(int(request.page), page_count)
    start = (page - 1) * budget
    displayed_groups = groups[start : start + budget]

    lines = ["sequenceDiagram"]
    for layer in context.layers:
        lines.append(
            "    participant "
            f"{_participant_id(layer.layer_id)} as "
            f"{_participant_alias(layer, _top_level_nodes(layer))}"
        )
    for group in displayed_groups:
        first = group[0]
        lines.append(
            "    "
            f"{_participant_id(first.source_layer_id)}->>"
            f"{_participant_id(first.target_layer_id)}: "
            f"{_aggregate_message(context, group, abstraction)}"
        )

    return MermaidRenderResult(
        source="\n".join(lines),
        scope=request.scope,
        abstraction_level=abstraction,
        total_edge_count=len(context.edge_records),
        represented_edge_count=len(filtered_records),
        displayed_edge_count=sum(len(group) for group in displayed_groups),
        total_message_count=len(groups),
        displayed_message_count=len(displayed_groups),
        page=page,
        page_count=page_count,
    )


def build_topology_sequence_mermaid(state: pte.TopologyEditorState) -> str:
    """Compatibility wrapper returning the default adaptive Mermaid source."""
    return render_topology_sequence_mermaid(state).source


__all__ = [
    "DEFAULT_MERMAID_MESSAGE_BUDGET",
    "MermaidRenderRequest",
    "MermaidRenderResult",
    "build_topology_sequence_mermaid",
    "render_topology_sequence_mermaid",
    "topology_sequence_element_ids",
    "topology_sequence_layer_pairs",
    "topology_sequence_owner_pairs",
]
