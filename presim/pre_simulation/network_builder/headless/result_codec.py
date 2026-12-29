"""Deterministic durable codec for rich Network review results."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
from shared_json_io import atomic_write_json_gzip, load_json

from pre_simulation.network_builder.runtime import network_sandbox_v0_0001 as runtime


SCHEMA_VERSION = "network_review_result.v1"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, set):
        return [_json_safe(child) for child in sorted(value, key=str)]
    item = getattr(value, "item", None)
    if callable(item):
        return _json_safe(item())
    raise TypeError(f"Unsupported Network review value: {type(value).__name__}")


def _graph_payload(graph: nx.Graph) -> dict[str, Any]:
    return {
        "directed": bool(graph.is_directed()),
        "graph": _json_safe(dict(graph.graph)),
        "nodes": [
            {"id": int(node), "attrs": _json_safe(dict(attrs))}
            for node, attrs in graph.nodes(data=True)
        ],
        "edges": [
            {
                "source": int(source),
                "target": int(target),
                "attrs": _json_safe(dict(attrs)),
            }
            for source, target, attrs in graph.edges(data=True)
        ],
    }


def _decode_graph(payload: Mapping[str, Any]) -> nx.Graph:
    graph: nx.Graph = nx.DiGraph() if bool(payload.get("directed")) else nx.Graph()
    graph.graph.update(dict(payload.get("graph") or {}))
    for node in payload.get("nodes") or []:
        graph.add_node(int(node["id"]), **dict(node.get("attrs") or {}))
    for edge in payload.get("edges") or []:
        graph.add_edge(
            int(edge["source"]),
            int(edge["target"]),
            **dict(edge.get("attrs") or {}),
        )
    return graph


def _positions(history: list[dict[int, tuple[int, int]]]) -> list[list[dict[str, Any]]]:
    return [
        [
            {"agent_id": int(agent_id), "position": [int(position[0]), int(position[1])]}
            for agent_id, position in frame.items()
        ]
        for frame in history
    ]


def _decode_positions(payload: list[Any]) -> list[dict[int, tuple[int, int]]]:
    return [
        {
            int(item["agent_id"]): (
                int(item["position"][0]),
                int(item["position"][1]),
            )
            for item in frame
        }
        for frame in payload
    ]


def _agent_metadata(payload: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"agent_id": int(agent_id), "metadata": _json_safe(dict(metadata))}
        for agent_id, metadata in payload.items()
    ]


def _decode_agent_metadata(payload: list[Any]) -> dict[int, dict[str, str]]:
    return {
        int(item["agent_id"]): dict(item.get("metadata") or {})
        for item in payload
    }


def _decisions(payload: Mapping[int, list[Any]]) -> list[dict[str, Any]]:
    return [
        {
            "source_agent_id": int(source_id),
            "decisions": [_json_safe(asdict(decision)) for decision in decisions],
        }
        for source_id, decisions in payload.items()
    ]


def _decode_decisions(payload: list[Any]) -> dict[int, list[runtime.HomophilyDecision]]:
    return {
        int(item["source_agent_id"]): [
            runtime.HomophilyDecision(**dict(decision))
            for decision in item.get("decisions") or []
        ]
        for item in payload
    }


def _layer_payload(result: runtime.LayerRunResult) -> dict[str, Any]:
    return {
        "layer_id": result.layer_id,
        "agent_type": result.agent_type,
        "module_id": result.module_id,
        "meeting_graph": _graph_payload(result.meeting_graph),
        "directed_graph": _graph_payload(result.directed_graph),
        "meetings": [_json_safe(asdict(item)) for item in result.meetings],
        "decisions": _decisions(result.decisions),
        "movement_history": _positions(result.movement_history),
        "movement_status_history": _json_safe(result.movement_status_history),
        "agent_metadata": _agent_metadata(result.agent_metadata),
        "final_positions": _positions([result.final_positions])[0],
        "steps_taken": int(result.steps_taken),
        "metadata": _json_safe(result.metadata),
        "interaction_logs": [_json_safe(asdict(item)) for item in result.interaction_logs],
    }


def _decode_layer(payload: Mapping[str, Any]) -> runtime.LayerRunResult:
    return runtime.LayerRunResult(
        layer_id=str(payload["layer_id"]),
        agent_type=str(payload["agent_type"]),
        module_id=str(payload["module_id"]),
        meeting_graph=_decode_graph(dict(payload["meeting_graph"])),
        directed_graph=_decode_graph(dict(payload["directed_graph"])),
        meetings=[runtime.MeetingRecord(**dict(item)) for item in payload.get("meetings") or []],
        decisions=_decode_decisions(list(payload.get("decisions") or [])),
        movement_history=_decode_positions(list(payload.get("movement_history") or [])),
        movement_status_history=list(payload.get("movement_status_history") or []),
        agent_metadata=_decode_agent_metadata(list(payload.get("agent_metadata") or [])),
        final_positions=_decode_positions([list(payload.get("final_positions") or [])])[0],
        steps_taken=int(payload.get("steps_taken", 0)),
        metadata=dict(payload.get("metadata") or {}),
        interaction_logs=[runtime.LLMInteractionLog(**dict(item)) for item in payload.get("interaction_logs") or []],
    )


def _order_payload(result: runtime.InterLayerOrderResult) -> dict[str, Any]:
    return {
        "order_id": result.order_id,
        "bottom_layer_id": result.bottom_layer_id,
        "top_layer_id": result.top_layer_id,
        "movement_history": _positions(result.movement_history),
        "movement_status_history": _json_safe(result.movement_status_history),
        "encounters": [_json_safe(asdict(item)) for item in result.encounters],
        "decisions": _decisions(result.decisions),
        "directed_graph": _graph_payload(result.directed_graph),
        "agent_metadata": _agent_metadata(result.agent_metadata),
        "final_positions": _positions([result.final_positions])[0],
        "steps_taken": int(result.steps_taken),
        "metadata": _json_safe(result.metadata),
        "interaction_logs": [_json_safe(asdict(item)) for item in result.interaction_logs],
    }


def _decode_order(payload: Mapping[str, Any]) -> runtime.InterLayerOrderResult:
    return runtime.InterLayerOrderResult(
        order_id=str(payload["order_id"]),
        bottom_layer_id=str(payload["bottom_layer_id"]),
        top_layer_id=str(payload["top_layer_id"]),
        movement_history=_decode_positions(list(payload.get("movement_history") or [])),
        movement_status_history=list(payload.get("movement_status_history") or []),
        encounters=[runtime.InterLayerEncounterRecord(**dict(item)) for item in payload.get("encounters") or []],
        decisions=_decode_decisions(list(payload.get("decisions") or [])),
        directed_graph=_decode_graph(dict(payload["directed_graph"])),
        agent_metadata=_decode_agent_metadata(list(payload.get("agent_metadata") or [])),
        final_positions=_decode_positions([list(payload.get("final_positions") or [])])[0],
        steps_taken=int(payload.get("steps_taken", 0)),
        metadata=dict(payload.get("metadata") or {}),
        interaction_logs=[runtime.LLMInteractionLog(**dict(item)) for item in payload.get("interaction_logs") or []],
    )


def encode_review_result(
    result: runtime.SequentialNetworkResult, metadata: Mapping[str, Any]
) -> bytes:
    payload = _review_payload(result, metadata)
    raw = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return gzip.compress(raw, compresslevel=9, mtime=0)


def _review_payload(
    result: runtime.SequentialNetworkResult,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": _json_safe(dict(metadata)),
        "result": {
            "isolated_layer_results": [_layer_payload(item) for item in result.isolated_layer_results],
            "inter_layer_results": [_order_payload(item) for item in result.inter_layer_results],
            "metadata": _json_safe(result.metadata),
        },
    }


def decode_review_result(content: bytes) -> dict[str, Any]:
    payload = json.loads(gzip.decompress(content).decode("utf-8"))
    return _decode_review_payload(payload)


def _decode_review_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported Network review result schema")
    result_payload = dict(payload["result"])
    result = runtime.SequentialNetworkResult(
        isolated_layer_results=[
            _decode_layer(dict(item))
            for item in result_payload.get("isolated_layer_results") or []
        ],
        inter_layer_results=[
            _decode_order(dict(item))
            for item in result_payload.get("inter_layer_results") or []
        ],
        metadata=dict(result_payload.get("metadata") or {}),
    )
    return {"result": result, "metadata": dict(payload.get("metadata") or {})}


def write_review_result(
    path: str | Path,
    result: runtime.SequentialNetworkResult,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    stored = atomic_write_json_gzip(path, _review_payload(result, metadata))
    return {
        "path": stored.path.name,
        "sha256": stored.sha256,
        "size": stored.size,
        "schema_version": SCHEMA_VERSION,
    }


def load_review_result(path: str | Path) -> dict[str, Any]:
    payload = load_json(path, expected_type=dict)
    return _decode_review_payload(payload)


__all__ = [
    "SCHEMA_VERSION",
    "decode_review_result",
    "encode_review_result",
    "load_review_result",
    "write_review_result",
]
