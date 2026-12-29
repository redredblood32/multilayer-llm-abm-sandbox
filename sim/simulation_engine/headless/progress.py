"""Durable UI progress projected from the frozen Simulation input and logs."""

from __future__ import annotations

import json
import shlex
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .models import (
    SimulationProgressElement,
    SimulationProgressSnapshot,
    SimulationRunState,
)
from .run_store import utc_now_iso


PREPARING_STEPS = (
    "preparing.start_worker",
    "preparing.protect_output",
    "preparing.initialize_processor",
)
RUNNING_STEPS = (
    "running.prepare_dp",
    "running.process_dp",
)
VERIFYING_STEPS = (
    "verifying.verify_output",
    "verifying.publish_handoff",
)

_TERMINAL_PHASES = frozenset({"completed", "failed", "cancelled"})
_ALLOWED_LOG_EVENTS = frozenset(
    {
        "run_start",
        "dp_start",
        "dp_roster",
        "cycle_start",
        "element_start",
        "element_processing_start",
        "element_skipped",
        "element_complete",
        "conditional_element_start",
        "conditional_element_complete",
        "tick_complete",
    }
)
_SEMANTIC_LOG_EVENTS = frozenset(
    {"dp_start", "dp_roster", "cycle_start", "tick_complete"}
)


@dataclass(frozen=True, slots=True)
class SimulationProgressContext:
    decision_points_total: int
    ticks_per_decision_point: int
    baseline_agent_total: int
    baseline_generator_total: int
    elements_by_id: Mapping[str, tuple[str, str]]
    step_types_by_index: Mapping[int, str]
    dynamic_step_indexes: frozenset[int]
    dynamic_step_ids: frozenset[str]

    def element(
        self, element_id: Any, *, step_index: Any = None, structure_id: Any = None,
    ) -> SimulationProgressElement:
        identifier = str(element_id or "").strip()
        element_type, element_name = self.elements_by_id.get(identifier, ("", ""))
        if not element_type:
            try:
                element_type = self.step_types_by_index.get(int(step_index), "")
            except (TypeError, ValueError):
                element_type = ""
        if element_type not in {"Agent", "Generator"}:
            element_type = "Agent"
        if not element_name:
            element_name = "Generator" if element_type == "Generator" else "Agent"
        return SimulationProgressElement(
            element_type=element_type,
            element_name=element_name,
            element_id=identifier or "unknown",
            structure_id=str(structure_id or "").strip(),
        )


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _normalized_element_type(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text == "generator":
        return "Generator"
    if text == "agent":
        return "Agent"
    return ""


def _identity_key(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def build_progress_context(step_0_plan: Mapping[str, Any]) -> SimulationProgressContext:
    run_config = step_0_plan.get("run_config")
    if not isinstance(run_config, Mapping):
        run_config = {}
    decision_points_total = _positive_int(run_config.get("decision_points"), 1)
    ticks_per_decision_point = _positive_int(
        run_config.get("ticks_per_decision_point"), 1
    )

    elements_by_id: dict[str, tuple[str, str]] = {}
    raw_elements = step_0_plan.get("elements")
    if isinstance(raw_elements, list):
        for raw_element in raw_elements:
            if not isinstance(raw_element, Mapping):
                continue
            element_id = str(raw_element.get("id") or "").strip()
            element_type = _normalized_element_type(raw_element.get("type"))
            if not element_id or not element_type:
                continue
            element_name = (
                str(raw_element.get("agent_type") or "Agent").strip()
                if element_type == "Agent"
                else "Generator"
            )
            elements_by_id[element_id] = (element_type, element_name or element_type)

    baseline = {"Agent": 0, "Generator": 0}
    step_types_by_index: dict[int, str] = {}
    dynamic_step_indexes: set[int] = set()
    dynamic_step_ids: set[str] = set()
    execution_plan = run_config.get("execution_plan")
    if isinstance(execution_plan, list):
        for step_index, step in enumerate(execution_plan, start=1):
            if not isinstance(step, Mapping):
                continue
            step_type = _normalized_element_type(step.get("element_type"))
            if step_type:
                step_types_by_index[step_index] = step_type
            raw_ids = step.get("element_ids")
            if raw_ids is None:
                dynamic_step_indexes.add(step_index)
                dynamic_step_ids.add(
                    str(step.get("step_id") or f"step_{step_index}")
                )
                continue
            if not isinstance(raw_ids, (list, tuple)):
                continue
            seen: set[str] = set()
            for element_id in raw_ids:
                identity = _identity_key(element_id)
                if identity in seen:
                    continue
                seen.add(identity)
                resolved_type = step_type
                if not resolved_type:
                    resolved_type = elements_by_id.get(str(element_id), ("", ""))[0]
                if resolved_type in baseline:
                    baseline[resolved_type] += ticks_per_decision_point
    else:
        step_types_by_index.update({1: "Generator", 2: "Agent"})
        dynamic_step_indexes.update({1, 2})
        dynamic_step_ids.update({"generator_cycle", "agent_cycle"})

    return SimulationProgressContext(
        decision_points_total=decision_points_total,
        ticks_per_decision_point=ticks_per_decision_point,
        baseline_agent_total=baseline["Agent"],
        baseline_generator_total=baseline["Generator"],
        elements_by_id=elements_by_id,
        step_types_by_index=step_types_by_index,
        dynamic_step_indexes=frozenset(dynamic_step_indexes),
        dynamic_step_ids=frozenset(dynamic_step_ids),
    )


def initial_progress_snapshot(
    state: SimulationRunState,
    context: SimulationProgressContext,
) -> SimulationProgressSnapshot:
    return SimulationProgressSnapshot(
        attempt_id=state.attempt_id,
        worker_instance_id=state.worker_instance_id,
        input_fingerprint=state.input_fingerprint,
        revision=0,
        phase="preparing_worker",
        active_minor_key=PREPARING_STEPS[0],
        completed_minor_keys=(),
        decision_point=0,
        decision_points_total=context.decision_points_total,
        ticks_per_decision_point=context.ticks_per_decision_point,
        agent_position=0,
        agent_total=0,
        generator_position=0,
        generator_total=0,
        active_elements=(),
        source_log_offset=0,
        updated_at=utc_now_iso(),
    )


def _next_snapshot(
    snapshot: SimulationProgressSnapshot,
    **changes: Any,
) -> SimulationProgressSnapshot:
    return replace(
        snapshot,
        **changes,
        revision=snapshot.revision + 1,
        updated_at=utc_now_iso(),
    )


def advance_progress_phase(
    snapshot: SimulationProgressSnapshot,
    phase: str,
) -> SimulationProgressSnapshot:
    if snapshot.phase in _TERMINAL_PHASES:
        return snapshot
    if phase == "preparing_worker":
        if snapshot.phase != "preparing_worker":
            return snapshot
        return snapshot
    if phase == "preparing_output":
        if snapshot.phase not in {"preparing_worker", "preparing_output"}:
            return snapshot
        if snapshot.phase == phase:
            return snapshot
        return _next_snapshot(
            snapshot,
            phase=phase,
            active_minor_key=PREPARING_STEPS[1],
            completed_minor_keys=(PREPARING_STEPS[0],),
        )
    if phase == "preparing_processor":
        if snapshot.phase not in {
            "preparing_worker",
            "preparing_output",
            "preparing_processor",
        }:
            return snapshot
        if snapshot.phase == phase:
            return snapshot
        return _next_snapshot(
            snapshot,
            phase=phase,
            active_minor_key=PREPARING_STEPS[2],
            completed_minor_keys=PREPARING_STEPS[:2],
        )
    if phase == "verifying_output":
        if snapshot.phase == "publishing_output":
            return snapshot
        if snapshot.phase == phase:
            return snapshot
        return _next_snapshot(
            snapshot,
            phase=phase,
            active_minor_key=VERIFYING_STEPS[0],
            completed_minor_keys=(),
            active_elements=(),
        )
    if phase == "publishing_output":
        if snapshot.phase in _TERMINAL_PHASES:
            return snapshot
        if snapshot.phase == phase:
            return snapshot
        return _next_snapshot(
            snapshot,
            phase=phase,
            active_minor_key=VERIFYING_STEPS[1],
            completed_minor_keys=(VERIFYING_STEPS[0],),
            active_elements=(),
        )
    if phase == "cancelling":
        if snapshot.phase == phase:
            return snapshot
        return _next_snapshot(snapshot, phase=phase)
    if phase in _TERMINAL_PHASES:
        return _next_snapshot(
            snapshot,
            phase=phase,
            active_minor_key=None,
            active_elements=(),
        )
    return snapshot


def parse_terminal_progress_line(
    raw_line: bytes | str,
    *,
    source_log_offset: int,
) -> dict[str, Any] | None:
    try:
        text = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else str(raw_line)
        tokens = shlex.split(text.strip())
    except (UnicodeDecodeError, ValueError):
        return None
    if len(tokens) < 3 or tokens[0] != "[SIM]":
        return None
    fields: dict[str, str] = {}
    for token in tokens[2:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key and key not in fields:
            fields[key] = value
    event = fields.pop("event", "")
    if event not in _ALLOWED_LOG_EVENTS:
        return None
    return {
        "event": event,
        "fields": fields,
        "source_log_offset": int(source_log_offset),
    }


def _field_int(fields: Mapping[str, Any], name: str, default: int = 0) -> int:
    try:
        value = int(fields.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _remove_completed_element(
    active_elements: Sequence[SimulationProgressElement],
    element_id: Any,
) -> tuple[SimulationProgressElement, ...]:
    target = str(element_id or "").strip()
    items = list(active_elements)
    for index in range(len(items) - 1, -1, -1):
        if items[index].element_id == target:
            del items[index]
            break
    return tuple(items)


def _append_unique_key(keys: tuple[str, ...], value: str) -> tuple[str, ...]:
    return keys if not value or value in keys else (*keys, value)


def _restored_keys(fields: Mapping[str, Any], name: str) -> set[str]:
    if name in fields:
        return set(json.loads(fields[name]))
    count = int(fields[name + "_parts"])
    return set(json.loads("".join(str(fields[f"{name}_{i}"]) for i in range(count))))


def reduce_progress_event(
    snapshot: SimulationProgressSnapshot,
    context: SimulationProgressContext,
    progress_event: Mapping[str, Any],
) -> SimulationProgressSnapshot:
    offset = _field_int(progress_event, "source_log_offset")
    if offset <= snapshot.source_log_offset:
        return snapshot
    if snapshot.phase in _TERMINAL_PHASES or snapshot.phase in {
        "verifying_output",
        "publishing_output",
    }:
        return _next_snapshot(snapshot, source_log_offset=offset)
    event = str(progress_event.get("event") or "")
    fields = progress_event.get("fields")
    if not isinstance(fields, Mapping) or event not in _ALLOWED_LOG_EVENTS:
        return _next_snapshot(snapshot, source_log_offset=offset)

    changes: dict[str, Any] = {"source_log_offset": offset}
    dp = _field_int(fields, "dp")
    if event == "dp_start":
        if dp < snapshot.decision_point or not (1 <= dp <= context.decision_points_total):
            return _next_snapshot(snapshot, **changes)
        if dp == snapshot.decision_point and snapshot.phase == "running":
            return _next_snapshot(snapshot, **changes)
        changes.update(
            phase="running",
            active_minor_key=RUNNING_STEPS[0],
            completed_minor_keys=(),
            decision_point=dp,
            agent_position=0,
            agent_total=0,
            generator_position=0,
            generator_total=0,
            active_elements=(),
            active_agents_at_dp=None,
            agents_total=None,
            active_generators_at_dp=None,
            dp_work_completed=0,
            dp_work_total=None,
            completed_dp_work_unit_keys=(),
            excluded_dp_work_unit_keys=(),
        )
        return _next_snapshot(snapshot, **changes)

    if dp and dp != snapshot.decision_point:
        return _next_snapshot(snapshot, **changes)

    if event == "dp_roster":
        if str(fields.get("metrics_available", "1")) == "0":
            return _next_snapshot(
                snapshot, **changes,
                active_agents_at_dp=None, agents_total=None,
                active_generators_at_dp=None, dp_work_total=None,
                dp_work_completed=0, completed_dp_work_unit_keys=(),
                excluded_dp_work_unit_keys=(),
            )
        active_agents = _field_int(fields, "active_agents")
        agents_total = _field_int(fields, "agents_total")
        active_generators = _field_int(fields, "active_generators")
        work_total = _field_int(fields, "work_total")
        if active_agents > agents_total:
            return _next_snapshot(snapshot, **changes)
        changes.update(
            phase="running",
            active_minor_key=RUNNING_STEPS[1],
            completed_minor_keys=(RUNNING_STEPS[0],),
            active_agents_at_dp=active_agents,
            agents_total=agents_total,
            active_generators_at_dp=active_generators,
            dp_work_total=max(snapshot.dp_work_completed, work_total),
        )
        if "completed_keys" in fields or "completed_keys_parts" in fields:
            completed = _restored_keys(fields, "completed_keys")
            excluded = _restored_keys(fields, "excluded_keys") - completed
            changes.update(
                dp_work_completed=len(completed),
                dp_work_total=work_total - len(excluded),
                completed_dp_work_unit_keys=tuple(sorted(completed)),
                excluded_dp_work_unit_keys=tuple(sorted(excluded)),
            )
        return _next_snapshot(snapshot, **changes)

    if event == "cycle_start":
        changes.update(
            phase="running",
            active_minor_key=RUNNING_STEPS[1],
            completed_minor_keys=(RUNNING_STEPS[0],),
        )
        return _next_snapshot(snapshot, **changes)

    if event == "element_start":
        # Retained as a diagnostic event for callback/log compatibility. The
        # authoritative current-element event is emitted only after validation.
        return _next_snapshot(snapshot, **changes)

    if event in {"element_processing_start", "conditional_element_start"}:
        step_index = fields.get("step_index")
        element = context.element(
            fields.get("element_id"),
            step_index=step_index,
            structure_id=fields.get("structure_id"),
        )
        changes.update(
            phase="running",
            active_minor_key=RUNNING_STEPS[1],
            completed_minor_keys=(RUNNING_STEPS[0],),
            active_elements=(*snapshot.active_elements, element),
        )
        return _next_snapshot(snapshot, **changes)

    if event == "element_skipped":
        work_unit_key = str(fields.get("work_unit_id") or "").strip()
        completed_keys = snapshot.completed_dp_work_unit_keys
        excluded_keys = snapshot.excluded_dp_work_unit_keys
        if (
            work_unit_key
            and work_unit_key not in completed_keys
            and work_unit_key not in excluded_keys
            and snapshot.dp_work_total is not None
        ):
            changes.update(
                dp_work_total=max(
                    snapshot.dp_work_completed,
                    snapshot.dp_work_total - 1,
                ),
                excluded_dp_work_unit_keys=_append_unique_key(
                    excluded_keys, work_unit_key
                ),
            )
        return _next_snapshot(snapshot, **changes)

    if event in {"element_complete", "conditional_element_complete"}:
        changes["active_elements"] = _remove_completed_element(
            snapshot.active_elements,
            fields.get("element_id"),
        )
        if event == "element_complete":
            work_unit_key = str(fields.get("work_unit_id") or "").strip()
            completed_keys = snapshot.completed_dp_work_unit_keys
            excluded_keys = snapshot.excluded_dp_work_unit_keys
            if (
                work_unit_key
                and work_unit_key not in completed_keys
                and work_unit_key not in excluded_keys
                and snapshot.dp_work_total is not None
            ):
                changes.update(
                    dp_work_completed=min(
                        snapshot.dp_work_total,
                        snapshot.dp_work_completed + 1,
                    ),
                    completed_dp_work_unit_keys=_append_unique_key(
                        completed_keys, work_unit_key
                    ),
                )
        return _next_snapshot(snapshot, **changes)

    if event == "tick_complete":
        changes.update(
            phase="running",
            active_minor_key=RUNNING_STEPS[1],
            completed_minor_keys=(RUNNING_STEPS[0],),
            active_elements=(),
        )
        return _next_snapshot(snapshot, **changes)

    return _next_snapshot(snapshot, **changes)


def _initial_from_store(run_store: Any) -> tuple[SimulationProgressContext, SimulationProgressSnapshot]:
    state = run_store.read_state()
    payload = run_store.read_input(expected_fingerprint=state.input_fingerprint)
    context = build_progress_context(payload["step_0_plan"])
    return context, initial_progress_snapshot(state, context)


def ensure_progress_snapshot(run_store: Any) -> SimulationProgressSnapshot | None:
    try:
        existing = run_store.read_progress_snapshot()
        if existing is not None:
            return existing
        _context, initial = _initial_from_store(run_store)
        return run_store.mutate_progress_snapshot(initial, lambda snapshot: snapshot)
    except Exception:
        return None


def project_progress_phase(run_store: Any, phase: str) -> SimulationProgressSnapshot | None:
    """Best-effort lifecycle projection that never controls worker execution."""
    try:
        _context, initial = _initial_from_store(run_store)
        return run_store.mutate_progress_snapshot(
            initial,
            lambda snapshot: advance_progress_phase(snapshot, phase),
        )
    except Exception:
        return None


class SimulationLogProgressObserver:
    """Tail the existing redacted terminal log and persist compact UI progress."""

    def __init__(
        self,
        run_store: Any,
        step_0_plan: Mapping[str, Any],
        *,
        detail_interval: float = 0.2,
        poll_interval: float = 0.05,
    ) -> None:
        self._run_store = run_store
        self._context = build_progress_context(step_0_plan)
        self._detail_interval = max(0.0, float(detail_interval))
        self._poll_interval = max(0.01, float(poll_interval))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        ensure_progress_snapshot(self._run_store)
        self._thread = threading.Thread(
            target=self._run,
            name="simulation-progress-observer",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _apply(self, events: Sequence[Mapping[str, Any]]) -> None:
        if not events:
            return
        try:
            _context, initial = _initial_from_store(self._run_store)

            def apply_all(snapshot: SimulationProgressSnapshot) -> SimulationProgressSnapshot:
                projected = snapshot
                for event in events:
                    projected = reduce_progress_event(projected, self._context, event)
                return projected

            self._run_store.mutate_progress_snapshot(initial, apply_all)
        except Exception:
            return

    def _run(self) -> None:
        pending: list[dict[str, Any]] = []
        last_flush = time.monotonic()
        snapshot = ensure_progress_snapshot(self._run_store)
        cursor = snapshot.source_log_offset if snapshot is not None else 0
        log_path = Path(self._run_store.worker_log_path)
        while not self._stop.is_set():
            progressed = False
            try:
                if log_path.is_file() and log_path.stat().st_size >= cursor:
                    with log_path.open("rb") as handle:
                        handle.seek(cursor)
                        while True:
                            line_start = handle.tell()
                            raw_line = handle.readline()
                            if not raw_line:
                                break
                            if not raw_line.endswith(b"\n"):
                                cursor = line_start
                                break
                            cursor = handle.tell()
                            progressed = True
                            event = parse_terminal_progress_line(
                                raw_line,
                                source_log_offset=cursor,
                            )
                            if event is None:
                                continue
                            pending.append(event)
                            if event["event"] in _SEMANTIC_LOG_EVENTS:
                                self._apply(pending)
                                pending.clear()
                                last_flush = time.monotonic()
            except OSError:
                pass
            now = time.monotonic()
            if pending and now - last_flush >= self._detail_interval:
                self._apply(pending)
                pending.clear()
                last_flush = now
            if not progressed:
                self._stop.wait(self._poll_interval)
        if pending:
            self._apply(pending)


__all__ = [
    "PREPARING_STEPS",
    "RUNNING_STEPS",
    "VERIFYING_STEPS",
    "SimulationLogProgressObserver",
    "SimulationProgressContext",
    "advance_progress_phase",
    "build_progress_context",
    "ensure_progress_snapshot",
    "initial_progress_snapshot",
    "parse_terminal_progress_line",
    "project_progress_phase",
    "reduce_progress_event",
]
