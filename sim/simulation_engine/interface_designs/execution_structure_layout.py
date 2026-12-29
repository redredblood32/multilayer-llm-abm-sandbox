"""Pure geometry for structured execution plans.

Outside occurrences stack in the regular column. A section occurrence places
its peers side by side as frames; each frame holds that structure's own
measured sub-model (order column plus local flow lanes, built by
``execution_canvas_layout.build_canvas_model``). Every section occurrence has
one entry bar above its frames and one join bar below the tallest frame.
Outside flows get lanes to the right of the widest section.

Route kinds: ``regular`` (arrow), ``conditional`` (arrow), ``match`` (thin,
no arrow), ``bar`` (entry/join bar) and ``link`` (regular line into a bar,
no arrow). Candidate links from a local stage to Outside occurrences run
from the Outside card's left edge down a trunk, across the section's entry
band and down the target lane's gutter.

Identities are 7-tuples ``[kind, item_id, occurrence, revision, token,
owner, section_occurrence]``; Outside items use section occurrence -1.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

from simulation_engine.interface_designs import execution_canvas_layout as flat

FRAME = "frame"
OUTSIDE = "Outside"
FRAME_PAD = 14
FRAME_HEADER = 40
FRAME_GAP = 32
ENTRY_GAP = 34
JOIN_GAP = 30
FRAME_COLOR = "#343434"
INACTIVE_COLOR = "#8d8d8d"
_SUB_TOP = 10  # sub-model content starts at its lane title (y=25) minus this


def _translate(sub: dict[str, Any], dx: float, dy: float) -> dict[str, Any]:
    moved = deepcopy(sub)
    for card in moved["cards"]:
        card["x0"] += dx; card["x1"] += dx; card["y0"] += dy; card["y1"] += dy
        for line in card["text"]:
            line["x"] += dx; line["y"] += dy
    for route in moved["routes"]:
        route["points"] = [(x + dx, y + dy) for x, y in route["points"]]
    for hit in moved["hit_targets"]:
        hit["x0"] += dx; hit["x1"] += dx; hit["y0"] += dy; hit["y1"] += dy
    for lane in moved["lanes"]:
        lane["x"] += dx
        lane["title_y"] = flat.LANE_TITLE_Y + dy
        lane["rule_y"] = flat.LANE_RULE_Y + dy
    return moved


def _content_bottom(sub: Mapping[str, Any]) -> float:
    if sub["cards"]:
        return max(card["y1"] for card in sub["cards"]) + 16
    return max(lane["rule_y"] for lane in sub["lanes"]) + 24 + 16


def _hits(card: Mapping[str, Any], identity: list) -> list[dict[str, Any]]:
    columns = math.ceil(card["width"] / flat._TILE)
    rows = math.ceil((card["y1"] - card["y0"]) / flat._TILE)
    height = card["y1"] - card["y0"]
    return [
        {
            "x0": card["x0"] + column * card["width"] / columns,
            "x1": card["x0"] + (column + 1) * card["width"] / columns,
            "y0": card["y0"] + row * height / rows,
            "y1": card["y0"] + (row + 1) * height / rows,
            "identity": identity,
        }
        for row in range(rows) for column in range(columns)
    ]


def build_structured_model(
    *,
    content: Any,
    outside: Mapping[str, Any],
    structures: Mapping[str, Mapping[str, Any]],
    outer_tokens: Sequence[Mapping[str, Any]],
    signature: str,
) -> dict[str, Any]:
    """Compose the whole plan.

    ``outside`` and each ``structures[sid]`` bundle: ``order``, ``flows``,
    ``stage_specs``, ``matches`` (local, by occurrence), ``lanes``, ``meta``,
    ``card_fields`` (callable or None), ``stage_owners``, ``match_texts`` and,
    for structures, ``cross`` {(flow_id, stage): {outside_occurrence: match}},
    ``initial_active`` and ``title``. ``outer_tokens`` lists the Outside order
    as {"kind": "card"} or {"kind": "section", "structure_ids": [...]}.
    """
    revision, token = signature[:16], signature[16:32]
    cards: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    hit_targets: list[dict[str, Any]] = []
    lanes: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    identities: list[list] = []

    def identify(card: dict[str, Any], owner: str, section_occurrence: int) -> list:
        kind, item, occurrence = card["key"][:3]
        identity = [kind, item, int(occurrence), revision, token, owner, int(section_occurrence)]
        card["key"] = (kind, item, int(occurrence), owner, int(section_occurrence))
        card["owner"] = owner
        card["section_occurrence"] = int(section_occurrence)
        identities.append(identity)
        return identity

    # --- per-structure sub-models (measured once, translated per occurrence) ---
    cross_by_structure: dict[str, list[tuple[tuple[str, int], int, dict]]] = {}
    subs: dict[str, dict[str, Any]] = {}
    for sid, bundle in structures.items():
        cross = [
            (key, int(occurrence), dict(match))
            for key, matches in dict(bundle.get("cross") or {}).items()
            for occurrence, match in sorted(matches.items())
        ]
        cross_by_structure[sid] = cross
        extra: dict[int, int] = {}
        for (flow_id, _), _, _ in cross:
            lane = int(bundle["lanes"].get(flow_id, 0))
            extra[lane] = extra.get(lane, 0) + 1
        subs[sid] = flat.build_canvas_model(
            ordered_tags=bundle["order"], flows=bundle["flows"], content=content,
            flow_stage_specs=bundle["stage_specs"], stage_matches=bundle["matches"],
            lane_by_flow=bundle["lanes"], flow_meta=bundle["meta"], raw_flows=bundle["flows"],
            signature=signature, card_fields=bundle.get("card_fields"),
            stage_owners=bundle.get("stage_owners"), match_texts=bundle.get("match_texts"),
            extra_entry_tracks=extra, order_title=f"{sid} order",
        )

    # --- Outside flow edges (needed for gutters and row gaps) ---
    outside_matches = dict(outside["matches"])
    outer_flow_ids = sorted(outside["lanes"], key=lambda fid: (outside["lanes"][fid], fid))
    outer_edges = [
        (flow_id, stage_index, int(occurrence), dict(match))
        for flow_id in outer_flow_ids
        for stage_index in range(len(outside["stage_specs"].get(flow_id, ())))
        for occurrence, match in sorted(outside_matches.get((flow_id, stage_index), {}).items())
    ]
    # Width and card ports are shared by all visits drawn on this canvas.
    cross_ports = Counter(
        source_occurrence
        for token_item in outer_tokens if token_item["kind"] == "section"
        for sid in token_item["structure_ids"]
        for _, source_occurrence, _ in cross_by_structure[sid]
    )
    cross_total = sum(cross_ports.values())
    trunk_width = (flat.TRACK * cross_total + 18) if cross_total else 0
    column_x = 28 + trunk_width
    card_by_occurrence: dict[int, dict[str, Any]] = {}

    # --- Outside cards measured with the shared card builder ---
    agent_by_id = {str(agent.agent_id): agent for agent in getattr(content, "agents", ())}
    block_by_id = {str(block.block_id): block for block in getattr(content, "blocks", ())}
    outer_order = list(outside["order"])
    outer_cards: dict[int, dict[str, Any]] = {}
    for occurrence, item in enumerate(outer_tokens):
        if item["kind"] != "card":
            continue
        tag = outer_order[occurrence]
        block = block_by_id.get(tag)
        kind = str(getattr(block, "kind", "unknown")) if block is not None else "unknown"
        fields = outside["card_fields"](tag, kind, occurrence) if outside.get("card_fields") else None
        members = [str(m) for m in getattr(block, "member_agent_ids", ())] if block else []
        outer_cards[occurrence] = flat._card(
            (flat.BLOCK, tag, occurrence),
            fields or flat._block_fields(tag, kind, members, agent_by_id, occurrence),
            0, occurrence, flat.REGULAR_COLOR, kind,
        )
    outgoing = cross_ports + Counter(occurrence for _, _, occurrence, _ in outer_edges)
    for occurrence, card in outer_cards.items():
        if outgoing.get(occurrence):
            card["height"] = max(card["height"], 2 * flat.PAD + outgoing[occurrence] * flat.TRACK)

    # --- vertical placement ---
    y = flat._FIRST_ROW_Y
    center_x = column_x + flat.CARD_WIDTH / 2
    previous_bottom: tuple[float, bool] | None = None  # (y, is_join)
    sections_info: list[dict[str, Any]] = []
    widest = column_x + flat.CARD_WIDTH
    outer_band_counts: dict[int, int] = {}
    for _, _, occurrence, _ in outer_edges:
        outer_band_counts[occurrence] = outer_band_counts.get(occurrence, 0) + 1

    def regular(points, source, target, kind="regular"):
        routes.append({"kind": kind, "color": flat.REGULAR_COLOR, "source": source, "target": target,
                       "points": points})

    previous_key = None
    for occurrence, item in enumerate(outer_tokens):
        if item["kind"] == "card":
            card = outer_cards[occurrence]
            card["x0"], card["x1"] = column_x, column_x + flat.CARD_WIDTH
            card["y0"], card["y1"] = y, y + card["height"]
            card["text"] = [
                dict(line, x=card["x0"] + flat.PAD, y=y + flat.PAD + flat.LINE * (position + 0.5))
                for position, line in enumerate(card["lines"])
            ]
            if previous_bottom is not None:
                regular([(center_x, previous_bottom[0] + 2), (center_x, y - 8)], previous_key, card["key"])
            identity = identify(card, OUTSIDE, -1)
            hit_targets.extend(_hits(card, identity))
            cards.append(card)
            card_by_occurrence[occurrence] = card
            previous_key = card["key"]
            previous_bottom = (card["y1"], False)
            bands = outer_band_counts.get(occurrence, 0)
            y = card["y1"] + max(flat._ROW_GAP, 24 + flat.TRACK * bands + 12)
            continue
        # Section occurrence: entry bar, cross band, peer frames, join bar.
        peers = list(item["structure_ids"])
        cross_here = sum(len(cross_by_structure.get(sid, ())) for sid in peers)
        entry_y = y
        frame_top = entry_y + ENTRY_GAP + flat.TRACK * cross_here
        x = column_x - FRAME_PAD
        placed = []
        for sid in peers:
            sub = subs[sid]
            inner_width = sub["width"] - 2 * 28
            dx = x + FRAME_PAD - 28
            dy = frame_top + FRAME_HEADER - (flat.LANE_TITLE_Y - _SUB_TOP) - _SUB_TOP
            moved = _translate(sub, dx, dy)
            bottom = _content_bottom(moved)
            frame = {
                "structure_id": sid, "section_occurrence": occurrence,
                "x0": x, "x1": x + inner_width + 2 * FRAME_PAD,
                "y0": frame_top, "y1": bottom + FRAME_PAD,
                "title": structures[sid].get("title", sid),
                "active": bool(structures[sid].get("initial_active", True)),
                "peers": [p for p in peers if p != sid],
            }
            placed.append((sid, moved, frame))
            x = frame["x1"] + FRAME_GAP
        join_y = max(frame["y1"] for _, _, frame in placed) + JOIN_GAP
        centers = [((frame["x0"] + frame["x1"]) / 2) for _, _, frame in placed]
        bar_left, bar_right = min([center_x, *centers]), max([center_x, *centers])
        entry_key = ("entry", occurrence)
        join_key = ("join", occurrence)
        if previous_bottom is not None:
            regular([(center_x, previous_bottom[0] + 2), (center_x, entry_y)], previous_key, entry_key, "link")
        regular([(bar_left, entry_y), (bar_right, entry_y)], entry_key, entry_key, "bar")
        regular([(bar_left, join_y), (bar_right, join_y)], join_key, join_key, "bar")
        for (sid, moved, frame), frame_center in zip(placed, centers):
            regular([(frame_center, entry_y), (frame_center, frame["y0"] - 8)], entry_key, (FRAME, sid, occurrence))
            regular([(frame_center, frame["y1"]), (frame_center, join_y)], (FRAME, sid, occurrence), join_key, "link")
            for card in moved["cards"]:
                identity = identify(card, sid, occurrence)
                hit_targets.extend(_hits(card, identity))
                cards.append(card)
            for route in moved["routes"]:
                route["source"] = (*route["source"], sid, occurrence)
                route["target"] = (*route["target"], sid, occurrence)
                routes.append(route)
            for lane in moved["lanes"]:
                lane["owner"] = sid
                lane["section_occurrence"] = occurrence
                lanes.append(lane)
            header_identity = [FRAME, sid, int(occurrence), revision, token, sid, int(occurrence)]
            identities.append(header_identity)
            frame["header_identity"] = header_identity
            header = {"x0": frame["x0"], "x1": frame["x1"], "y0": frame["y0"], "y1": frame["y0"] + FRAME_HEADER,
                      "width": frame["x1"] - frame["x0"]}
            hit_targets.extend(_hits(header, header_identity))
            frames.append(frame)
            widest = max(widest, frame["x1"])
        sections_info.append({
            "occurrence": occurrence, "entry_y": entry_y, "join_y": join_y, "frames": placed,
            "cross_band_top": entry_y + 16,
        })
        previous_key = join_key
        previous_bottom = (join_y, True)
        y = join_y + flat._ROW_GAP

    rows_bottom = y

    # --- Outside flow lanes to the right of the widest section ---
    lanes.insert(0, {"index": 0, "title": "Outside order", "color": flat.REGULAR_COLOR, "id": None,
                     "x": column_x, "width": flat.CARD_WIDTH, "owner": OUTSIDE, "section_occurrence": -1})
    incoming: dict[tuple, int] = {}
    for flow_id, stage_index, _, _ in outer_edges:
        incoming[(flow_id, stage_index)] = incoming.get((flow_id, stage_index), 0) + 1
    lane_x = widest + 56 + flat.TRACK * len(outer_edges)
    stage_cards: dict[tuple[str, int], dict[str, Any]] = {}
    for lane_index, flow_id in enumerate(outer_flow_ids, start=1):
        meta = outside["meta"].get(flow_id, {})
        color = str(meta.get("color", flat.MUTED_COLOR))
        lanes.append({"index": lane_index, "title": f"Conditional · {meta.get('label', flow_id)}",
                      "color": color, "id": flow_id, "x": lane_x, "width": flat.CARD_WIDTH,
                      "owner": OUTSIDE, "section_occurrence": -1})
        stage_y = flat._FIRST_ROW_Y
        previous_stage = None
        for stage_index, stage in enumerate(outside["stage_specs"].get(flow_id, ())):
            matched = sorted(outside_matches.get((flow_id, stage_index), {}))
            card = flat._card(
                (flat.FLOW, flow_id, stage_index),
                flat._stage_fields(stage, stage_index, matched,
                                   (outside.get("stage_owners") or {}).get((flow_id, stage_index)),
                                   (outside.get("match_texts") or {}).get((flow_id, stage_index))),
                lane_index, stage_index, color,
                "generator" if stage.get("kind") == "generator" else "condition",
            )
            ports = incoming.get((flow_id, stage_index), 0)
            card["height"] = max(card["height"], 2 * flat.PAD + ports * flat.TRACK)
            card["x0"], card["x1"] = lane_x, lane_x + flat.CARD_WIDTH
            card["y0"], card["y1"] = stage_y, stage_y + card["height"]
            card["text"] = [
                dict(line, x=card["x0"] + flat.PAD, y=stage_y + flat.PAD + flat.LINE * (position + 0.5))
                for position, line in enumerate(card["lines"])
            ]
            if previous_stage is not None:
                cx = lane_x + flat.CARD_WIDTH / 2
                routes.append({"kind": "conditional", "color": color, "source": previous_stage["key"],
                               "target": (flat.FLOW, flow_id, stage_index, OUTSIDE, -1),
                               "points": [(cx, previous_stage["y1"] + 2), (cx, stage_y - 8)]})
            identity = identify(card, OUTSIDE, -1)
            hit_targets.extend(_hits(card, identity))
            cards.append(card)
            stage_cards[(flow_id, stage_index)] = card
            previous_stage = card
            stage_y = card["y1"] + 44
        lane_x += flat.CARD_WIDTH + 56 + flat.TRACK * sum(
            1 for edge in outer_edges if outer_flow_ids.index(edge[0]) == lane_index
        )

    def port_y(card, count, port):
        return card["y0"] + flat.PAD + (card["y1"] - card["y0"] - 2 * flat.PAD) * (port + 0.5) / max(count, 1)

    source_ports: dict[int, int] = {}
    target_ports: dict[tuple, int] = {}
    band_tracks: dict[int, int] = {}
    entry_tracks: dict[str, int] = {}
    for index, (flow_id, stage_index, occurrence, match) in enumerate(outer_edges):
        source = card_by_occurrence.get(occurrence)
        target = stage_cards.get((flow_id, stage_index))
        if source is None or target is None:
            continue
        sy = port_y(source, outgoing.get(occurrence, 1), source_ports.get(occurrence, 0))
        source_ports[occurrence] = source_ports.get(occurrence, 0) + 1
        ty = port_y(target, incoming[(flow_id, stage_index)], target_ports.get((flow_id, stage_index), 0))
        target_ports[(flow_id, stage_index)] = target_ports.get((flow_id, stage_index), 0) + 1
        sx = source["x1"] + flat._EDGE_MARGIN + index * flat.TRACK
        tx = target["x0"] - flat._EDGE_MARGIN - entry_tracks.get(flow_id, 0) * flat.TRACK
        entry_tracks[flow_id] = entry_tracks.get(flow_id, 0) + 1
        band = source["y1"] + 24 + band_tracks.get(occurrence, 0) * flat.TRACK
        band_tracks[occurrence] = band_tracks.get(occurrence, 0) + 1
        routes.append({
            "kind": "match", "color": target["color"], "source": source["key"], "target": target["key"],
            "points": [(source["x1"], sy), (sx, sy), (sx, band), (tx, band), (tx, ty), (target["x0"], ty)],
            "element_ids": [str(item) for item in match.get("element_ids", ())],
        })

    # --- cross-scope candidate links into structure lanes ---
    trunk = 0
    for info in sections_info:
        band = 0
        for sid, moved, frame in info["frames"]:
            sub_edges: dict[int, int] = {}
            for edge in moved["edges"]:
                sub_edges[edge["lane"]] = sub_edges.get(edge["lane"], 0) + 1
            lane_used: dict[int, int] = {}
            target_counts: dict[tuple, int] = {}
            for key, occurrence, _ in cross_by_structure.get(sid, ()):
                target_counts[key] = target_counts.get(key, 0) + 1
            target_used: dict[tuple, int] = {}
            for (flow_id, stage_index), occurrence, match in cross_by_structure.get(sid, ()):
                source = card_by_occurrence.get(occurrence)
                target = next((card for card in moved["cards"]
                               if card["key"][:3] == (flat.FLOW, flow_id, stage_index)), None)
                if source is None or target is None:
                    continue
                lane = int(structures[sid]["lanes"].get(flow_id, 0))
                local_in = sum(1 for e in moved["edges"] if e["target"] == (flat.FLOW, flow_id, stage_index))
                count = local_in + target_counts[(flow_id, stage_index)]
                port = local_in + target_used.get((flow_id, stage_index), 0)
                target_used[(flow_id, stage_index)] = target_used.get((flow_id, stage_index), 0) + 1
                sy = port_y(source, outgoing.get(occurrence, 1), source_ports.get(occurrence, 0))
                source_ports[occurrence] = source_ports.get(occurrence, 0) + 1
                ty = port_y(target, count, port)
                trunk_x = column_x - 12 - trunk * flat.TRACK
                trunk += 1
                band_y = info["cross_band_top"] + band * flat.TRACK
                band += 1
                gutter_x = target["x0"] - flat._EDGE_MARGIN - (sub_edges.get(lane, 0) + lane_used.get(lane, 0)) * flat.TRACK
                lane_used[lane] = lane_used.get(lane, 0) + 1
                routes.append({
                    "kind": "match", "color": target["color"], "source": source["key"], "target": target["key"],
                    "points": [(source["x0"], sy), (trunk_x, sy), (trunk_x, band_y), (gutter_x, band_y),
                               (gutter_x, ty), (target["x0"], ty)],
                    "element_ids": [str(item) for item in match.get("element_ids", ())],
                    "cross_scope": True,
                })

    crossings = flat.bridge_routes(routes)
    right = max([card["x1"] for card in cards] + [frame["x1"] for frame in frames] + [column_x + flat.CARD_WIDTH])
    bottom = max([card["y1"] for card in cards] + [frame["y1"] for frame in frames] + [rows_bottom - flat._ROW_GAP])
    return {
        "structured": True,
        "cards": cards,
        "lanes": lanes,
        "routes": routes,
        "crossings": crossings,
        "hit_targets": hit_targets,
        "frames": frames,
        "identities": identities,
        "order": outer_order,
        "flow_ids": outer_flow_ids,
        "width": right + 28,
        "height": max(flat._MIN_CANVAS_HEIGHT, bottom + 24),
        "font_size": flat.FONT,
        "line_height": flat.LINE,
        "padding": flat.PAD,
        "signature": signature,
        "revision": revision,
        "token": token,
    }


def valid_structured_selection(model: Mapping[str, Any], selected: Any) -> bool:
    if not isinstance(selected, (list, tuple)) or len(selected) != 7:
        return False
    if selected[3] != model.get("revision") or selected[4] != model.get("token"):
        return False
    wanted = list(selected)
    return any(identity == wanted for identity in model.get("identities", ()) if identity[0] != FRAME)
