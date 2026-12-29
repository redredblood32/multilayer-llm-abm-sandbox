"""Pure pixel geometry for the production execution canvas.

Shared card/text/bounds/route/hit geometry so the rendered figure and its
selection hit targets can never disagree. Matching, validation, commit and
reset stay in ``sim_loop_config``; this module receives production match
results and lane numbers and only measures and routes. No Streamlit, Plotly
or mock imports.

Coordinate system: top-left origin, pixels at 100% zoom. Rendering scales
every coordinate and font together. Route meanings are distinct: the regular
order lane draws one solid arrow between consecutive occurrences, conditional
flows draw solid arrows in their stable flow color between their own stages,
and candidate matches are thin solid lines without arrowheads through
dedicated gutters (an association, never a promised delivery).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
import textwrap
from typing import Any, Mapping, Sequence

# 13px base text sits inside the 13-14px wrapped-text window.
FONT = 13
LINE = 20
# Card padding is at the required 16px minimum; the wrap bound stays
# deterministic for the monospace rendering.
PAD = 16
TRACK = 8
CARD_WIDTH = 340
# Overview scale; Reset restores the native readable card size.
MIN_ZOOM = 0.10
MAX_ZOOM = 2.0

REGULAR_COLOR = "#f5f5f5"
MUTED_COLOR = "#8d8d8d"
SELECTED_COLOR = "#8fb7ff"
CARD_FILL = "#050505"
SELECTED_FILL = "#090909"

BLOCK = "block"
FLOW = "flow"

LANE_TITLE_Y = 25
LANE_RULE_Y = 63
_FIRST_ROW_Y = 86
_ROW_GAP = 52
_BAND_OFFSET = 24
_MIN_ROW_HEIGHT = 80
_TILE = 30
_EDGE_MARGIN = 20
_CROSSING_GAP = 3
_MIN_CANVAS_HEIGHT = 300


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=lambda item: str(item))
    return str(value)


def content_signature(
    content: Any,
    ordered_tags: Sequence[str],
    flows: Sequence[Mapping[str, Any]],
) -> str:
    """One full-content signature for session caches.

    The key covers the complete ``SimLoopContent`` (blocks, members, agent
    types, layers, colors, options), the ordered execution occurrences and the
    normalized flows. It is derived from plain data, never from a mutable
    model identity, so equal content rebuilds hit and changed content misses.
    """

    payload = {
        "blocks": [
            {
                "block_id": str(block.block_id),
                "kind": str(block.kind),
                "member_agent_ids": [str(item) for item in block.member_agent_ids],
            }
            for block in getattr(content, "blocks", ())
        ],
        "agents": [
            {
                "agent_id": str(agent.agent_id),
                "layer_ids": [int(layer) for layer in agent.layer_ids],
                "agent_type": agent.agent_type,
            }
            for agent in getattr(content, "agents", ())
        ],
        "lifecycle_colors": [str(color) for color in getattr(content, "lifecycle_colors", ())],
        "execution_options": [str(option) for option in getattr(content, "execution_options", ())],
        "ordered_tags": [str(tag) for tag in ordered_tags],
        "flows": deepcopy(list(flows)),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        default=_json_default,
        separators=(",", ":"),
    )
    return sha256(encoded.encode("utf-8")).hexdigest()


def _wrap(value: str, width: int) -> list[str]:
    lines = textwrap.wrap(
        str(value),
        width=max(8, width),
        replace_whitespace=True,
        break_long_words=True,
    )
    return lines or ["—"]


def _card(
    key: tuple[str, str, int],
    fields: list[tuple[str, str]],
    lane: int,
    row: int,
    color: str,
    kind: str,
) -> dict[str, Any]:
    chars = math.floor((CARD_WIDTH - 2 * PAD) / (FONT * 0.61))
    lines: list[dict[str, Any]] = []
    for field_index, (label, value) in enumerate(fields):
        text = (f"{label}: " if label else "") + str(value)
        for part in _wrap(text, chars):
            lines.append({"text": part, "heading": field_index == 0})
    return {
        "key": key,
        "kind": kind,
        "lane": lane,
        "row": row,
        "color": color,
        "width": CARD_WIDTH,
        "height": 2 * PAD + LINE * len(lines),
        "lines": lines,
    }


def _block_fields(
    tag: str,
    kind: str,
    member_ids: Sequence[str],
    agent_by_id: Mapping[str, Any],
    occurrence: int,
) -> list[tuple[str, str]]:
    layer_ids = sorted(
        {
            int(layer)
            for member in member_ids
            for layer in getattr(agent_by_id.get(member), "layer_ids", ())
        }
    )
    fields = [
        ("", f"Step {occurrence + 1} · {kind.title()}"),
        ("", tag),
        ("Layers", ", ".join(str(layer) for layer in layer_ids) or "—"),
    ]
    if kind == "cluster":
        fields.append(("Agents", str(len(member_ids))))
        fields.append(("Internal order", "deterministic preview · runtime randomizes"))
    elif kind == "agent":
        agent = agent_by_id.get(tag)
        agent_type = getattr(agent, "agent_type", None)
        if agent_type:
            fields.append(("Agent type", str(agent_type)))
    elif kind == "unknown":
        fields.append(("Status", "Unknown execution tag"))
    fields.append(("Action", "Dock and send"))
    return fields


def _stage_fields(
    stage: Mapping[str, Any],
    stage_index: int,
    matched_occurrences: Sequence[int],
    owner: str | None = None,
    match_text: str | None = None,
) -> list[tuple[str, str]]:
    suffix = f" · {owner}" if owner else ""
    if stage.get("kind") == "generator":
        fields: list[tuple[str, str]] = [
            ("", f"Stage {stage_index + 1} · Generator"),
            ("Generator", str(stage.get("generator_id", "")) + suffix),
        ]
    else:
        fields = [("", f"Stage {stage_index + 1} · Agent condition{suffix}")]
        if stage.get("layer") is not None:
            fields.append(("Layer", str(stage["layer"])))
        if stage.get("agent_type"):
            fields.append(("Agent type", str(stage["agent_type"])))
        if stage.get("agent_ids"):
            fields.append(("Agents", ", ".join(str(item) for item in stage["agent_ids"])))
        if stage.get("color"):
            fields.append(("Color is", str(stage["color"])))
    fields.append(("Action", "Dock and send"))
    fields.append(
        (
            "Matching order steps",
            match_text
            if match_text is not None
            else ", ".join(str(occurrence + 1) for occurrence in matched_occurrences) or "None",
        )
    )
    return fields


def bridge_routes(routes: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Split horizontal candidate links at every crossing vertical.

    Horizontal candidate links bridge the small gap at every crossing
    vertical; uninterrupted vertical routes pass straight through, so a
    crossing can never read as a junction. Sets ``segments`` on every route
    and returns the crossing points.
    """
    verticals = [
        (route_index, point_a[0], min(point_a[1], point_b[1]), max(point_a[1], point_b[1]))
        for route_index, route in enumerate(routes)
        for point_a, point_b in zip(route["points"], route["points"][1:])
        if point_a[0] == point_b[0]
    ]
    crossings: list[tuple[float, float]] = []
    for route_index, route in enumerate(routes):
        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for point_a, point_b in zip(route["points"], route["points"][1:]):
            if point_a[1] != point_b[1] or route["kind"] != "match":
                segments.append((point_a, point_b))
                continue
            low, high = sorted((point_a[0], point_b[0]))
            cuts = sorted(
                {
                    vertical_x
                    for other, vertical_x, top, bottom in verticals
                    if other != route_index
                    and low + 5 < vertical_x < high - 5
                    and top < point_a[1] < bottom
                }
            )
            start = low
            for cut_x in cuts:
                segments.append(((start, point_a[1]), (cut_x - _CROSSING_GAP, point_a[1])))
                start = cut_x + _CROSSING_GAP
                crossings.append((cut_x, point_a[1]))
            segments.append(((start, point_a[1]), (high, point_a[1])))
        route["segments"] = segments
    return crossings


def build_canvas_model(
    *,
    ordered_tags: Sequence[str],
    flows: Sequence[Mapping[str, Any]],
    content: Any,
    flow_stage_specs: Mapping[str, Sequence[Mapping[str, Any]]],
    stage_matches: Mapping[tuple[str, int], Mapping[int, Mapping[str, Any]]],
    lane_by_flow: Mapping[str, int],
    flow_meta: Mapping[str, Mapping[str, str]],
    raw_flows: Sequence[Mapping[str, Any]] | None = None,
    signature: str = "",
    card_fields=None,
    stage_owners: Mapping[tuple[str, int], str] | None = None,
    match_texts: Mapping[tuple[str, int], str] | None = None,
    extra_entry_tracks: Mapping[int, int] | None = None,
    order_title: str = "Regular execution order",
) -> dict[str, Any]:
    """Measure cards, route every candidate match and return shared geometry.

    ``stage_matches`` carries the production matching results keyed by
    ``(flow_id, stage_index)`` and then by occurrence index; this function
    never re-matches. ``lane_by_flow`` must assign every flow a unique lane
    number of one or more (zero is the regular order lane).

    Structure frames reuse this builder with optional hooks: ``card_fields``
    (tag, kind, occurrence) returns fields for native non-cycle steps,
    ``stage_owners`` and ``match_texts`` label stages that target another
    owner, and ``extra_entry_tracks`` widens a lane's entry gutter for links
    routed in from outside the frame. Without hooks the output is unchanged.
    """

    order = [str(tag) for tag in ordered_tags]
    normalized_flows = [
        deepcopy(dict(flow))
        for flow in flows
        if isinstance(flow, Mapping) and str(flow.get("flow_id", "")).strip()
    ]
    flow_ids_in_lane_order = sorted(
        (str(flow.get("flow_id", "")).strip() for flow in normalized_flows),
        key=lambda flow_id: (int(lane_by_flow.get(flow_id, 0)), flow_id),
    )

    assigned_lanes = [int(lane_by_flow.get(flow_id, 0)) for flow_id in flow_ids_in_lane_order]
    if any(lane < 1 for lane in assigned_lanes):
        raise ValueError("every conditional flow needs a lane number of one or more")
    if len(set(assigned_lanes)) != len(assigned_lanes):
        raise ValueError("each conditional flow needs its own lane")

    agent_by_id = {
        str(agent.agent_id): agent for agent in getattr(content, "agents", ())
    }
    block_by_id = {
        str(block.block_id): block for block in getattr(content, "blocks", ())
    }

    revision = signature[:16]
    token = signature[16:32]

    cards: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for occurrence, tag in enumerate(order):
        block = block_by_id.get(tag)
        kind = str(getattr(block, "kind", "unknown")) if block is not None else "unknown"
        members = [str(item) for item in getattr(block, "member_agent_ids", ())] if block else []
        fields = card_fields(tag, kind, occurrence) if card_fields is not None else None
        cards.append(
            _card(
                (BLOCK, tag, occurrence),
                fields or _block_fields(tag, kind, members, agent_by_id, occurrence),
                0,
                occurrence,
                REGULAR_COLOR,
                kind,
            )
        )

    for flow_id in flow_ids_in_lane_order:
        lane = int(lane_by_flow[flow_id])
        stages = list(flow_stage_specs.get(flow_id, ()))
        for stage_index, stage in enumerate(stages):
            matches = dict(stage_matches.get((flow_id, stage_index), {}))
            matched_occurrences = sorted(matches)
            cards.append(
                _card(
                    (FLOW, flow_id, stage_index),
                    _stage_fields(
                        stage, stage_index, matched_occurrences,
                        (stage_owners or {}).get((flow_id, stage_index)),
                        (match_texts or {}).get((flow_id, stage_index)),
                    ),
                    lane,
                    stage_index,
                    str(flow_meta.get(flow_id, {}).get("color", MUTED_COLOR)),
                    "generator" if stage.get("kind") == "generator" else "condition",
                )
            )
            for occurrence in matched_occurrences:
                match = matches[occurrence]
                edges.append(
                    {
                        "source": (BLOCK, order[occurrence], occurrence),
                        "target": (FLOW, flow_id, stage_index),
                        "lane": lane,
                        "band": max(occurrence, stage_index),
                        "color": str(flow_meta.get(flow_id, {}).get("color", MUTED_COLOR)),
                        "element_ids": [str(item) for item in match.get("element_ids", ())],
                    }
                )

    by_key = {card["key"]: card for card in cards}
    outgoing = Counter(edge["source"] for edge in edges)
    incoming = Counter(edge["target"] for edge in edges)
    for card in cards:
        ports = max(outgoing[card["key"]], incoming[card["key"]])
        if ports:
            card["height"] = max(card["height"], 2 * PAD + ports * TRACK)

    lane_edges = Counter(edge["lane"] for edge in edges)
    lanes: list[dict[str, Any]] = [
        {"index": 0, "title": order_title, "color": REGULAR_COLOR, "id": None}
    ]
    for lane_index, flow_id in enumerate(flow_ids_in_lane_order, start=1):
        label = str(flow_meta.get(flow_id, {}).get("label", flow_id))
        lanes.append(
            {
                "index": lane_index,
                "title": f"Conditional · {label}",
                "color": str(flow_meta.get(flow_id, {}).get("color", MUTED_COLOR)),
                "id": flow_id,
            }
        )
    x = 28
    for lane_index, lane in enumerate(lanes):
        lane["x"] = x
        lane["width"] = CARD_WIDTH
        for card in cards:
            if card["lane"] == lane_index:
                card["x0"], card["x1"] = x, x + CARD_WIDTH
        next_lane = lane_index + 1
        # The first gutter carries every source track plus lane-one entries;
        # later gutters carry only their own lane's entry tracks.
        gutter = 56 + TRACK * (
            lane_edges[next_lane] + (len(edges) if lane_index == 0 else 0)
            + int((extra_entry_tracks or {}).get(next_lane, 0))
        )
        x += CARD_WIDTH + gutter

    band_counts = Counter(edge["band"] for edge in edges)
    row_count = max([card["row"] + 1 for card in cards] or [1])
    row_bottoms: dict[int, int] = {}
    y = _FIRST_ROW_Y
    for row in range(row_count):
        height = max(
            [card["height"] for card in cards if card["row"] == row] or [_MIN_ROW_HEIGHT]
        )
        for card in cards:
            if card["row"] == row:
                card["y0"], card["y1"] = y, y + card["height"]
                card["text"] = [
                    dict(line, x=card["x0"] + PAD, y=y + PAD + LINE * (position + 0.5))
                    for position, line in enumerate(card["lines"])
                ]
        row_bottoms[row] = y + height
        # The gap under each row scales with its horizontal match tracks so
        # band routes never run through the next row of cards.
        y += height + max(_ROW_GAP, _BAND_OFFSET + TRACK * band_counts[row] + 12)

    routes: list[dict[str, Any]] = []

    def _add_route(kind: str, color: str, source: tuple, target: tuple, points: list) -> None:
        routes.append(
            {
                "kind": kind,
                "color": color,
                "source": source,
                "target": target,
                "points": points,
            }
        )

    regular_cards = sorted(
        (card for card in cards if card["lane"] == 0), key=lambda card: card["row"]
    )
    for previous, following in zip(regular_cards, regular_cards[1:]):
        center_x = (previous["x0"] + previous["x1"]) / 2
        _add_route(
            "regular",
            REGULAR_COLOR,
            previous["key"],
            following["key"],
            [(center_x, previous["y1"] + 2), (center_x, following["y0"] - 8)],
        )

    for flow_id in flow_ids_in_lane_order:
        stage_cards = sorted(
            (card for card in cards if card["key"][0] == FLOW and card["key"][1] == flow_id),
            key=lambda card: card["row"],
        )
        color = str(flow_meta.get(flow_id, {}).get("color", MUTED_COLOR))
        for previous, following in zip(stage_cards, stage_cards[1:]):
            center_x = (previous["x0"] + previous["x1"]) / 2
            _add_route(
                "conditional",
                color,
                previous["key"],
                following["key"],
                [(center_x, previous["y1"] + 2), (center_x, following["y0"] - 8)],
            )

    source_ports: defaultdict = defaultdict(int)
    target_ports: defaultdict = defaultdict(int)
    band_tracks: defaultdict = defaultdict(int)
    entry_tracks: defaultdict = defaultdict(int)

    def _port_y(card: dict[str, Any], count: int, port: int) -> float:
        return card["y0"] + PAD + (card["height"] - 2 * PAD) * (port + 0.5) / count

    for index, edge in enumerate(edges):
        source = by_key[edge["source"]]
        target = by_key[edge["target"]]
        source_y = _port_y(source, outgoing[source["key"]], source_ports[source["key"]])
        target_y = _port_y(target, incoming[target["key"]], target_ports[target["key"]])
        source_ports[source["key"]] += 1
        target_ports[target["key"]] += 1
        source_x = lanes[0]["x"] + CARD_WIDTH + _EDGE_MARGIN + index * TRACK
        target_x = target["x0"] - _EDGE_MARGIN - entry_tracks[edge["lane"]] * TRACK
        band_y = row_bottoms[edge["band"]] + _BAND_OFFSET + band_tracks[edge["band"]] * TRACK
        band_tracks[edge["band"]] += 1
        entry_tracks[edge["lane"]] += 1
        _add_route(
            "match",
            edge["color"],
            edge["source"],
            edge["target"],
            [
                (source["x1"], source_y),
                (source_x, source_y),
                (source_x, band_y),
                (target_x, band_y),
                (target_x, target_y),
                (target["x0"], target_y),
            ],
        )

    crossings = bridge_routes(routes)

    hit_targets: list[dict[str, Any]] = []
    for card in cards:
        columns = math.ceil(card["width"] / _TILE)
        rows = math.ceil(card["height"] / _TILE)
        identity = [
            card["key"][0],
            card["key"][1],
            int(card["key"][2]),
            revision,
            token,
        ]
        for tile_row in range(rows):
            for tile_column in range(columns):
                hit_targets.append(
                    {
                        "x0": card["x0"] + tile_column * card["width"] / columns,
                        "x1": card["x0"] + (tile_column + 1) * card["width"] / columns,
                        "y0": card["y0"] + tile_row * card["height"] / rows,
                        "y1": card["y0"] + (tile_row + 1) * card["height"] / rows,
                        "identity": identity,
                    }
                )

    return {
        "cards": cards,
        "lanes": lanes,
        "routes": routes,
        "crossings": crossings,
        "hit_targets": hit_targets,
        "edges": edges,
        "order": order,
        "flow_ids": flow_ids_in_lane_order,
        "flow_stage_specs": {
            flow_id: [deepcopy(dict(stage)) for stage in flow_stage_specs.get(flow_id, ())]
            for flow_id in flow_ids_in_lane_order
        },
        "raw_flows": [deepcopy(dict(flow)) for flow in (raw_flows or normalized_flows)],
        "stage_matches": {
            key: {int(occurrence): deepcopy(dict(match)) for occurrence, match in matches.items()}
            for key, matches in stage_matches.items()
        },
        "flow_meta": deepcopy(dict(flow_meta)),
        "width": lanes[-1]["x"] + CARD_WIDTH + 28 if lanes else 2 * 28 + CARD_WIDTH,
        "height": max(_MIN_CANVAS_HEIGHT, y + 12) if cards else _MIN_CANVAS_HEIGHT,
        "font_size": FONT,
        "line_height": LINE,
        "padding": PAD,
        "legend": [
            {
                "style": "regular",
                "label": "Regular order →",
                "color": REGULAR_COLOR,
            },
            {
                "style": "conditional",
                "label": "Conditional stage arrows →",
                "color": "var(--flow-color)",
            },
            {
                "style": "match",
                "label": "Matching blocks · thin line, no arrow",
                "color": MUTED_COLOR,
            },
        ],
        "signature": signature,
        "revision": revision,
        "token": token,
    }


def valid_selection(model: Mapping[str, Any], selected: Any) -> bool:
    """A selection stays valid only for this revision and occurrence identity."""

    if model.get("structured"):
        # Structured plans: 7-part identities [kind, id, occurrence, revision,
        # token, owner, section occurrence]; structure headers never select.
        if not isinstance(selected, (list, tuple)) or len(selected) != 7:
            return False
        wanted = list(selected)
        return wanted[0] != "frame" and wanted in model.get("identities", ())
    if not isinstance(selected, (list, tuple)) or len(selected) != 5:
        return False
    kind, item_id, occurrence, revision, token = selected
    if revision != model.get("revision") or token != model.get("token"):
        return False
    if not isinstance(occurrence, int) or isinstance(occurrence, bool) or occurrence < 0:
        return False
    if kind == BLOCK:
        order = list(model.get("order", ()))
        return occurrence < len(order) and order[occurrence] == str(item_id)
    if kind == FLOW:
        flow_id = str(item_id)
        if flow_id not in set(model.get("flow_ids", ())):
            return False
        stages = model.get("flow_stage_specs", {}).get(flow_id, ())
        return occurrence < len(stages)
    return False


def selected_key(model: Mapping[str, Any], selected: Any) -> tuple[str, str, int] | None:
    if not valid_selection(model, selected):
        return None
    if model.get("structured"):
        return (str(selected[0]), str(selected[1]), int(selected[2]), str(selected[5]), int(selected[6]))
    return (str(selected[0]), str(selected[1]), int(selected[2]))
