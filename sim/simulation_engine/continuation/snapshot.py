"""Typed capture and restore of the full processor state at safe boundaries.

Snapshots are taken at committed decision-point barriers — quiescent points
between DPs where every invocation has terminated, all deliveries settled and
no lifecycle finalizer is pending. A barrier snapshot contains the complete
typed state needed to resume in a fresh process: scientific RNG streams, ABM
world state, network graphs, per-element memory/lifecycle state, generator
persistent state, the Reflection collector, reports/cursors and counters.

Restore rebuilds derived views without re-initialization, new random draws,
graph-version increments or LLM calls. Element objects themselves are
re-materialized from the frozen step-0 plan (structure), then the committed
state is installed into them (values). Missing restore contracts fail closed
with :class:`UnsupportedRestoreContractError` — never a fabricated empty
state.
"""

from __future__ import annotations

import json
import random
from typing import Any

import numpy as np

from .codecs import CodecError, decode_state, encode_state
from .provider import StateIntegrityError, UnsupportedRestoreContractError

PROCESSOR_SNAPSHOT_VERSION = "simulation_processor_snapshot.v2"
REFERENCE_SNAPSHOT_VERSION = "simulation_processor_snapshot.v3"

# Data fields only; workers, callables, locks and retrieval indexes are reconstructed.
_ELEMENT_FIELDS = (
    "network", "routing_network_snapshot", "ABM_snapshot", "ABM_snapshot_temporal", "ABM_snapshot_spatial",
    "json_task", "tool_id", "tools_detected", "decomposed_tools",
    "_pending_lifecycle_requests", "_agentic_invocation_counter",
    "_tool_provenance_queue", "_active_decision_context_id",
    "agentic_answer_ledger", "agentic_response_records", "generation_pipeline",
    "pipeline_rejections", "pdf_uploads",
)


def export_processor_state(processor: Any) -> dict[str, Any]:
    """Export the complete typed processor state as a codec envelope."""
    return encode_state(export_processor_payload(processor))


def export_processor_payload(processor: Any, *, streaming: bool = False, artifacts=None) -> dict[str, Any]:
    """Synchronous capture input. Streaming views belong to this owner call only.

    The default is the unchanged full-export oracle. Streaming defers only
    snapshot copies, preserving each subsystem's existing normalization.
    """
    payload: dict[str, Any] = {
        "schema_version": REFERENCE_SNAPSHOT_VERSION if artifacts is not None else PROCESSOR_SNAPSHOT_VERSION,
        "run_id": processor.run_id,
        "seed": processor.seed,
        "decision_points": processor.decision_points,
        "ticks_per_decision_point": processor.ticks_per_decision_point,
        "rng": _export_rng(processor),
        "abm": _export_subsystem(processor, "abm", streaming=streaming),
        "network": _export_subsystem(processor, "network_obj", streaming=streaming),
        "elements": _export_elements(processor, streaming=streaming, artifacts=artifacts),
        "lifecycle": {
            "element_lifecycle_state": getattr(processor, "element_lifecycle_state", {}),
            "events": getattr(processor, "_lifecycle_events", []) if streaming else list(getattr(processor, "_lifecycle_events", [])),
            "revision": int(getattr(processor, "_lifecycle_revision", 0)),
        },
        "errors": getattr(processor, "_errors", []) if streaming else list(getattr(processor, "_errors", [])),
        "plugins_used": sorted(getattr(processor, "_plugins_used", set())),
        "initialized": bool(getattr(processor, "_initialized", False)),
    }
    controller = getattr(processor, "continuation", None)
    if controller is not None:
        payload["run_cursor"] = controller.export_run_cursor()
    reflection = getattr(processor, "reflection_collector", None)
    if reflection is not None:
        payload["reflection"] = _export_subsystem(processor, "reflection_collector", streaming=streaming)
    structures = getattr(processor, "structures", None)
    if structures:
        # Optional key: plans without structures keep the exact legacy payload.
        payload["structures"] = {
            "states": {sid: structure.export_state() for sid, structure in structures.items()},
            # Run-level diagnostics of sections already joined: Continue must
            # report the whole run, not only the work done after the restore.
            "section_reports": json.loads(json.dumps(
                list(getattr(processor, "_structure_section_reports", []) or []), default=str)),
        }
        capacity = getattr(processor, "structure_capacity", None)
        if capacity is not None and hasattr(capacity, "export_counters"):
            payload["structures"]["capacity"] = capacity.export_counters()
    return payload


def restore_processor_state(processor: Any, envelope: dict[str, Any]) -> None:
    """Install a committed snapshot into a freshly materialized processor."""
    try:
        payload = decode_state(envelope)
    except CodecError as exc:
        raise StateIntegrityError(
            f"Processor snapshot failed codec validation: {exc}"
        ) from exc
    restore_processor_payload(processor, payload)


def restore_processor_payload(processor: Any, payload: Any, *, owned: bool = False) -> None:
    """Install a completely verified logical payload, with RNG installed last."""
    try:
        _install_processor_payload(processor, payload, owned=owned)
    except StateIntegrityError:
        raise
    except Exception as exc:
        raise StateIntegrityError(f'Checkpoint restore contract failed: {exc}') from exc


def _install_processor_payload(processor: Any, payload: Any, *, owned: bool) -> None:
    artifacts = getattr(getattr(getattr(processor, 'continuation', None), 'store', None), 'embeddings', None)
    expected_version = REFERENCE_SNAPSHOT_VERSION if artifacts is not None else PROCESSOR_SNAPSHOT_VERSION
    if not isinstance(payload, dict) or payload.get("schema_version") != expected_version:
        raise StateIntegrityError("Unsupported processor snapshot schema")
    if payload.get("run_id") != processor.run_id:
        raise StateIntegrityError(
            "Processor snapshot run identity mismatch: "
            f"snapshot={payload.get('run_id')} engine={processor.run_id}"
        )
    if payload.get("seed") != processor.seed:
        raise StateIntegrityError("Processor snapshot seed differs from frozen plan")
    if (
        payload.get("decision_points") != processor.decision_points
        or payload.get("ticks_per_decision_point") != processor.ticks_per_decision_point
    ):
        raise StateIntegrityError("Processor snapshot execution dimensions differ")

    # Verify all vector dependencies before mutating any live subsystem. Keep
    # strong references until every registry has acquired its immutable array.
    verified_arrays = {}
    if artifacts is not None:
        from .embedding_artifacts import references
        verified_arrays = {key:artifacts.resolve(ref) for key,ref in references(payload).items()}
    take = payload.pop if owned else payload.get
    _import_subsystem(processor, "abm", take("abm", None))
    _import_subsystem(processor, "network_obj", take("network", None))
    _import_elements(processor, take("elements", None), artifacts=artifacts, owned=owned)
    lifecycle = take("lifecycle", None) or {}
    processor.element_lifecycle_state = lifecycle.get("element_lifecycle_state") or {}
    processor._lifecycle_events = list(lifecycle.get("events") or [])
    processor._lifecycle_revision = int(lifecycle.get("revision") or 0)
    processor._errors = list(take("errors", None) or [])
    processor._plugins_used = set(take("plugins_used", None) or [])
    if take("initialized", False):
        processor._initialized = True
    reflection_envelope = take("reflection", None)
    if reflection_envelope is not None:
        collector = getattr(processor, "reflection_collector", None)
        adopt = getattr(collector, "import_owned_continuation_state", None)
        if owned and callable(adopt):
            adopt(reflection_envelope)
        else:
            _import_subsystem(processor, "reflection_collector", reflection_envelope)
    elif getattr(processor, "reflection_collector", None) is not None:
        raise StateIntegrityError(
            "Snapshot carries no Reflection state while the engine materialized "
            "a collector; resuming would fabricate an empty Reflection history"
        )
    structures = getattr(processor, "structures", None) or {}
    structure_payload = take("structures", None)
    if structures or structure_payload:
        states = (structure_payload or {}).get("states") or {}
        if set(states) != set(structures):
            raise StateIntegrityError(
                "Snapshot structure registry differs from the frozen plan: "
                f"snapshot={sorted(states)} engine={sorted(structures)}"
            )
        for structure_id, structure in structures.items():
            structure.import_state(states[structure_id])
        if structure_payload and "section_reports" in structure_payload:
            processor._structure_section_reports = json.loads(json.dumps(structure_payload["section_reports"]))
        capacity = getattr(processor, "structure_capacity", None)
        if structure_payload and capacity is not None:
            counters = structure_payload.get("capacity") or {}
            controller = getattr(processor, "continuation", None)
            if controller is not None:
                counters = controller.store.recovered_capacity_counters(counters)
            capacity.import_counters(counters)
    _import_rng(processor, payload.get("rng"))
    controller = getattr(processor, "continuation", None)
    if controller is not None and payload.get("run_cursor") is not None:
        controller.import_run_cursor(payload["run_cursor"])
    controller_or_none = getattr(processor, "continuation", None)
    if controller_or_none is not None:
        controller_or_none.note_snapshot_restored(payload)


def _export_rng(processor: Any) -> dict[str, Any]:
    abm_rng = getattr(getattr(processor, "abm", None), "_rng", None)

    def _py_state(rng: random.Random) -> dict[str, Any]:
        version, internal, gauss_next = rng.getstate()
        return {
            "version": int(version),
            "state": [int(part) for part in internal],
            "gauss_next": gauss_next,
        }

    exported: dict[str, Any] = {
        "python_global": _py_state(random),
    }
    kind, key, pos, has_gauss, cached = np.random.get_state()
    exported["numpy_global"] = {
        "kind": str(kind),
        "key": [int(part) for part in key],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }
    if abm_rng is not None:
        exported["abm"] = _py_state(abm_rng)
    return exported


def _import_rng(processor: Any, state: Any) -> None:
    if not isinstance(state, dict):
        raise StateIntegrityError("Snapshot RNG section is missing")

    def _restore_py(rng: random.Random, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise StateIntegrityError("Python RNG state section is invalid")
        rng.setstate(
            (
                int(payload["version"]),
                tuple(int(part) for part in payload["state"]),
                (
                    float(payload["gauss_next"])
                    if payload.get("gauss_next") is not None
                    else None
                ),
            )
        )

    try:
        _restore_py(random, state.get("python_global"))
        np_state = state.get("numpy_global")
        if np_state is not None:
            if not isinstance(np_state, dict):
                raise StateIntegrityError("NumPy RNG state section is invalid")
            np.random.set_state(
                (
                    str(np_state["kind"]),
                    np.array([int(part) for part in np_state["key"]], dtype=np.uint32),
                    int(np_state["pos"]),
                    int(np_state["has_gauss"]),
                    float(np_state["cached_gaussian"]),
                )
            )
        abm_state = state.get("abm")
        abm_rng = getattr(getattr(processor, "abm", None), "_rng", None)
        if abm_state is not None and abm_rng is not None:
            _restore_py(abm_rng, abm_state)
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise StateIntegrityError(f"Snapshot RNG restore failed: {exc}") from exc


def _export_subsystem(processor: Any, attribute: str, *, streaming: bool = False) -> Any:
    subsystem = getattr(processor, attribute, None)
    if subsystem is None:
        return None
    export = getattr(subsystem, "export_continuation_state", None)
    if not callable(export):
        raise UnsupportedRestoreContractError(
            f"Subsystem {attribute!r} ({type(subsystem).__name__}) has no "
            "continuation export contract; resumable runs are refused"
        )
    if streaming and attribute == "reflection_collector":
        return export(streaming=True)
    return export()


def _import_subsystem(processor: Any, attribute: str, envelope: Any) -> None:
    if envelope is None:
        return
    subsystem = getattr(processor, attribute, None)
    if subsystem is None:
        raise StateIntegrityError(
            f"Snapshot contains state for missing subsystem {attribute!r}"
        )
    restore = getattr(subsystem, "import_continuation_state", None)
    if not callable(restore):
        raise UnsupportedRestoreContractError(
            f"Subsystem {attribute!r} ({type(subsystem).__name__}) has no "
            "continuation restore contract; resumable runs are refused"
        )
    restore(envelope)


def _export_elements(processor: Any, *, streaming: bool = False, artifacts=None) -> Any:
    if streaming:
        from .chunks import SequenceView
        return SequenceView(lambda: _iter_export_elements(processor, streaming=True, artifacts=artifacts), force_items=True)
    return list(_iter_export_elements(processor, artifacts=artifacts))


def _iter_export_elements(processor: Any, *, streaming: bool = False, artifacts=None):
    for element_id, element_obj in processor.elements.items():
        entry: dict[str, Any] = {
            "element_id": [type(element_id).__name__, _plain(element_id)],
            "element_type": str(
                getattr(element_obj, "element_type", "") or ""
            ).strip().lower(),
            "element_active": bool(getattr(element_obj, "element_active", False)),
        }
        entry["runtime_fields"] = {name: getattr(element_obj, name) for name in _ELEMENT_FIELDS
                                   if hasattr(element_obj, name)}
        lifecycle_runtime = getattr(element_obj, "lifecycle_runtime", None)
        if lifecycle_runtime is not None:
            export = getattr(lifecycle_runtime, "export_state", None)
            if not callable(export):
                raise UnsupportedRestoreContractError(
                    f"Element {element_id!r} lifecycle runtime has no export "
                    "contract; resumable runs are refused"
                )
            entry["lifecycle_runtime"] = export()
        elif entry["element_type"] == "agent":
            # Lifecycle state is required mutable Agent state; an Agent
            # without it must be a legitimately unconfigured one. Record its
            # absence explicitly so restore can tell the two cases apart.
            entry["lifecycle_runtime"] = None
        memory_obj = _memory_of(element_obj)
        if memory_obj is not None:
            export = getattr(memory_obj, "export_continuation_state", None)
            if not callable(export):
                raise UnsupportedRestoreContractError(
                    "Agent Memory has no continuation export contract"
                )
            entry["memory"] = export(streaming=True) if streaming else export()
        registry = getattr(element_obj, "pathway_retrieval_registry", None)
        if registry is not None:
            entry["retrieval_registry"] = registry.export_continuation_state(artifacts=artifacts) if artifacts is not None else registry.export_continuation_state()
        generator_state = getattr(element_obj, "export_continuation_state", None)
        if (
            entry["element_type"] == "generator"
            and callable(generator_state)
        ):
            entry["generator"] = generator_state(streaming=True) if streaming else generator_state()
        yield entry


def _import_elements(processor: Any, entries: Any, *, artifacts=None, owned=False) -> None:
    if not isinstance(entries, list):
        raise StateIntegrityError("Snapshot element section is missing")
    for index, entry in enumerate(entries):
        if owned:
            entries[index] = None
        kind_name, plain_id = entry["element_id"]
        element_id = plain_id if kind_name in ("str", "int", "float", "bool", "NoneType") else plain_id
        element_obj = processor.elements.get(element_id)
        if element_obj is None:
            raise StateIntegrityError(
                f"Snapshot references unknown element id: {plain_id!r}"
            )
        observed_type = str(
            getattr(element_obj, "element_type", "") or ""
        ).strip().lower()
        if observed_type != entry["element_type"]:
            raise StateIntegrityError(
                f"Element {plain_id!r} type changed between snapshot and plan"
            )
        element_obj.element_active = bool(entry.get("element_active", True))
        for name, value in entry.get("runtime_fields", {}).items():
            if name not in _ELEMENT_FIELDS:
                raise StateIntegrityError(f"Unknown element runtime field: {name}")
            setattr(element_obj, name, value)
        lifecycle_envelope = entry.get("lifecycle_runtime")
        if lifecycle_envelope is not None:
            lifecycle_runtime = getattr(element_obj, "lifecycle_runtime", None)
            if lifecycle_runtime is None:
                raise StateIntegrityError(
                    f"Snapshot holds lifecycle state for element {plain_id!r} "
                    "but the materialized element has none"
                )
            restore = getattr(lifecycle_runtime, "import_state", None)
            if not callable(restore):
                raise UnsupportedRestoreContractError(
                    f"Element {plain_id!r} lifecycle runtime has no restore "
                    "contract; resumable runs are refused"
                )
            restore(lifecycle_envelope)
        memory_envelope = entry.get("memory")
        if memory_envelope is not None:
            memory_obj = _memory_of(element_obj)
            if memory_obj is None:
                raise StateIntegrityError(
                    f"Snapshot holds Memory for element {plain_id!r} but the "
                    "materialized element has no Memory system"
                )
            restore = getattr(memory_obj, "import_continuation_state", None)
            if not callable(restore):
                raise UnsupportedRestoreContractError(
                    "Agent Memory has no continuation restore contract"
                )
            restore(memory_envelope)
        if "retrieval_registry" in entry:
            if artifacts is not None:
                element_obj.pathway_retrieval_registry.import_continuation_state(entry["retrieval_registry"], artifacts=artifacts)
            else:
                element_obj.pathway_retrieval_registry.import_continuation_state(entry["retrieval_registry"])
        generator_envelope = entry.get("generator")
        if generator_envelope is not None:
            restore = getattr(element_obj, "import_continuation_state", None)
            if not callable(restore):
                raise UnsupportedRestoreContractError(
                    f"Generator {plain_id!r} has no continuation restore contract"
                )
            restore(generator_envelope)


def _memory_of(element_obj: Any) -> Any:
    builder = getattr(element_obj, "build_memory_system", None)
    if callable(builder):
        return builder()
    return getattr(element_obj, "memory", None)


def _plain(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    raise UnsupportedRestoreContractError(f"Unsupported scientific value: {type(value).__name__}")


def _encode_keys(mapping: Any) -> Any:
    if isinstance(mapping, dict):
        return [
            {"k": _plain(key), "v": _encode_keys(value)}
            for key, value in mapping.items()
        ]
    if isinstance(mapping, (list, tuple)):
        return [_encode_keys(item) for item in mapping]
    return _plain(mapping)


def _decode_keys(value: Any) -> Any:
    if isinstance(value, list) and value and isinstance(value[0], dict) and set(value[0]) == {"k", "v"}:
        return {_decode_key(entry["k"]): _decode_keys(entry["v"]) for entry in value}
    if isinstance(value, list):
        return [_decode_keys(item) for item in value]
    return value


def _decode_key(key: Any) -> Any:
    # Key encoding keeps JSON types; complex keys were flattened via _plain.
    if isinstance(key, list) and len(key) == 2 and key[0] in ("list", "tuple"):
        return tuple(key[1]) if key[0] == "tuple" else list(key[1])
    return key


__all__ = [
    "PROCESSOR_SNAPSHOT_VERSION",
    "export_processor_state",
    "restore_processor_state",
]
