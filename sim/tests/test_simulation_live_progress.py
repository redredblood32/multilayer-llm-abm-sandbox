from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace

from simulation_engine.headless import api
from simulation_engine.headless.models import SimulationRunState
from simulation_engine.headless.progress import (
    RUNNING_STEPS,
    SimulationLogProgressObserver,
    advance_progress_phase,
    build_progress_context,
    initial_progress_snapshot,
    parse_terminal_progress_line,
    reduce_progress_event,
)
from simulation_engine.headless.run_store import SimulationRunStore, utc_now_iso
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime


def _plan() -> dict:
    return {
        "run_config": {
            "run_id": "progress-run",
            "decision_points": 2,
            "ticks_per_decision_point": 1,
            "execution_plan": [
                {
                    "step_id": "generator-cycle",
                    "type": "element_cycle",
                    "element_type": "Generator",
                    "element_ids": ["gen-1"],
                },
                {
                    "step_id": "agent-cycle",
                    "type": "element_cycle",
                    "element_type": "Agent",
                    "element_ids": ["agent-1", "agent-2", "agent-2"],
                },
                {
                    "step_id": "agent-repeat",
                    "type": "element_cycle",
                    "element_type": "Agent",
                    "element_ids": ["agent-1"],
                },
            ],
        },
        "elements": [
            {"id": "gen-1", "type": "generator"},
            {"id": "agent-1", "type": "agent", "agent_type": "Researcher"},
            {"id": "agent-2", "type": "agent", "agent_type": "Analyst"},
        ],
    }


def _state() -> SimulationRunState:
    now = utc_now_iso()
    return SimulationRunState(
        attempt_id="simulation_attempt_progress",
        project_id="project-progress",
        run_id="progress-run",
        worker_instance_id="worker-progress",
        input_fingerprint="f" * 64,
        revision=0,
        status="starting",
        phase="starting",
        committed_sequence=0,
        created_at=now,
        updated_at=now,
    )


def _event(offset: int, event: str, **fields: object) -> dict:
    return {
        "source_log_offset": offset,
        "event": event,
        "fields": fields,
    }


def test_reported_dp3_uses_authoritative_roster_and_work_progress() -> None:
    context = build_progress_context(_plan())
    snapshot = initial_progress_snapshot(_state(), context)

    snapshot = reduce_progress_event(snapshot, context, _event(10, "dp_start", dp=1))
    assert snapshot.active_minor_key == RUNNING_STEPS[0]
    assert snapshot.has_authoritative_dp_metrics is False

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            20,
            "dp_roster",
            dp=1,
            active_agents=2,
            agents_total=20,
            active_generators=1,
            work_total=3,
        ),
    )
    assert snapshot.has_authoritative_dp_metrics is True
    assert (snapshot.active_agents_at_dp, snapshot.agents_total) == (2, 20)
    assert snapshot.active_generators_at_dp == 1
    assert snapshot.decision_point_progress_percent == 0

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            30,
            "element_processing_start",
            dp=1,
            tick=1,
            step_id="generator-cycle",
            step_index=1,
            element_id="gen-1",
            work_unit_id="dp1-generator",
        ),
    )
    assert snapshot.active_minor_key == RUNNING_STEPS[1]
    assert snapshot.current_element is not None
    assert snapshot.current_element.element_name == "Generator"

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            40,
            "element_complete",
            dp=1,
            element_id="gen-1",
            work_unit_id="dp1-generator",
        ),
    )
    assert snapshot.decision_point_progress_percent == 33
    assert snapshot.current_element is None

    # These are the reported frozen schedule positions 16-18. They remain
    # diagnostic candidates only and can never become the visible element.
    for offset, inactive_id in enumerate(
        ("agent-16", "agent-17", "agent-18"), start=50
    ):
        snapshot = reduce_progress_event(
            snapshot,
            context,
            _event(offset, "element_start", dp=1, element_id=inactive_id),
        )
        assert snapshot.current_element is None
        assert snapshot.decision_point_progress_percent == 33

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            55,
            "element_start",
            dp=1,
            element_id="agent-2",
            element_progress="15/20",
        ),
    )
    assert (snapshot.active_agents_at_dp, snapshot.agents_total) == (2, 20)
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            60,
            "element_processing_start",
            dp=1,
            step_index=2,
            element_id="agent-2",
            work_unit_id="dp1-agent-2",
        ),
    )
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            70,
            "element_complete",
            dp=1,
            element_id="agent-2",
            work_unit_id="dp1-agent-2",
        ),
    )
    assert snapshot.decision_point_progress_percent == 67

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            75,
            "element_start",
            dp=1,
            element_id="agent-11",
            element_progress="19/20",
        ),
    )
    assert (snapshot.active_agents_at_dp, snapshot.agents_total) == (2, 20)
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            80,
            "element_processing_start",
            dp=1,
            step_index=2,
            element_id="agent-11",
            work_unit_id="dp1-agent-11",
        ),
    )
    assert snapshot.current_element is not None
    assert snapshot.current_element.element_id == "agent-11"
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            90,
            "element_complete",
            dp=1,
            element_id="agent-11",
            work_unit_id="dp1-agent-11",
        ),
    )
    assert snapshot.decision_point_progress_percent == 100


def test_conditional_work_stays_inside_parent_progress_unit() -> None:
    context = build_progress_context(_plan())
    snapshot = initial_progress_snapshot(_state(), context)
    snapshot = reduce_progress_event(snapshot, context, _event(10, "dp_start", dp=1))
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            15,
            "dp_roster",
            dp=1,
            active_agents=2,
            agents_total=2,
            active_generators=0,
            work_total=1,
        ),
    )
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            20,
            "element_processing_start",
            dp=1,
            step_index=2,
            element_id="agent-1",
            work_unit_id="parent-unit",
        ),
    )
    assert snapshot.current_element is not None
    assert snapshot.current_element.element_name == "Researcher"
    assert snapshot.dp_work_total == 1

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            30,
            "conditional_element_start",
            dp=1,
            element_id="agent-2",
        ),
    )
    assert snapshot.current_element is not None
    assert snapshot.current_element.element_name == "Analyst"
    assert snapshot.dp_work_total == 1
    assert snapshot.decision_point_progress_percent == 0

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(40, "conditional_element_complete", dp=1, element_id="agent-2"),
    )
    assert snapshot.current_element is not None
    assert snapshot.current_element.element_id == "agent-1"

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            50,
            "element_complete",
            dp=1,
            element_id="agent-1",
            work_unit_id="parent-unit",
        ),
    )
    assert snapshot.decision_point_progress_percent == 100
    assert snapshot.current_element is None

    snapshot = reduce_progress_event(snapshot, context, _event(70, "dp_start", dp=2))
    assert snapshot.decision_point == 2
    assert snapshot.has_authoritative_dp_metrics is False
    assert snapshot.dp_work_completed == 0


def test_inactive_frozen_work_is_removed_without_progress_regression() -> None:
    context = build_progress_context(_plan())
    snapshot = initial_progress_snapshot(_state(), context)
    snapshot = reduce_progress_event(snapshot, context, _event(10, "dp_start", dp=1))
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            20,
            "dp_roster",
            dp=1,
            active_agents=3,
            agents_total=3,
            active_generators=1,
            work_total=4,
        ),
    )
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            30,
            "element_complete",
            dp=1,
            element_id="gen-1",
            work_unit_id="generator",
        ),
    )
    assert snapshot.decision_point_progress_percent == 25

    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            40,
            "element_skipped",
            dp=1,
            element_id="agent-3",
            work_unit_id="agent-3-future-tick",
            reason="element_inactive",
        ),
    )
    assert snapshot.dp_work_total == 3
    assert snapshot.dp_work_completed == 1
    assert snapshot.decision_point_progress_percent == 33

    duplicate = reduce_progress_event(
        snapshot,
        context,
        _event(
            50,
            "element_skipped",
            dp=1,
            element_id="agent-3",
            work_unit_id="agent-3-future-tick",
            reason="element_inactive",
        ),
    )
    assert duplicate.dp_work_total == 3
    assert duplicate.decision_point_progress_percent == 33


def test_progress_is_bounded_deduplicated_and_empty_work_is_complete() -> None:
    context = build_progress_context(_plan())
    snapshot = initial_progress_snapshot(_state(), context)
    snapshot = reduce_progress_event(snapshot, context, _event(10, "dp_start", dp=1))
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            20,
            "dp_roster",
            dp=1,
            active_agents=0,
            agents_total=2,
            active_generators=0,
            work_total=0,
        ),
    )
    assert snapshot.decision_point_progress_percent == 100

    snapshot = reduce_progress_event(snapshot, context, _event(30, "dp_start", dp=2))
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            40,
            "dp_roster",
            dp=2,
            active_agents=1,
            agents_total=2,
            active_generators=0,
            work_total=1,
        ),
    )
    snapshot = reduce_progress_event(
        snapshot,
        context,
        _event(
            50,
            "element_complete",
            dp=2,
            element_id="agent-1",
            work_unit_id="failed-but-processed",
            status="error",
        ),
    )
    assert snapshot.dp_work_completed == 1
    assert snapshot.decision_point_progress_percent == 100

    duplicate = reduce_progress_event(
        snapshot,
        context,
        _event(
            60,
            "element_complete",
            dp=2,
            element_id="agent-1",
            work_unit_id="failed-but-processed",
            status="error",
        ),
    )
    assert duplicate.dp_work_completed == 1
    assert duplicate.decision_point_progress_percent == 100


def test_runtime_roster_counts_lifecycle_state_and_top_level_units() -> None:
    owner = object.__new__(runtime.processor)
    owner.ticks_per_decision_point = 2
    owner.elements = {
        "gen-1": SimpleNamespace(
            element_type="Generator", element_active=True, run=lambda: None
        ),
        "gen-off": SimpleNamespace(
            element_type="Generator", element_active=False, run=lambda: None
        ),
        "agent-1": SimpleNamespace(
            element_type="Agent", element_active=True, run=lambda: None
        ),
        "agent-2": SimpleNamespace(
            element_type="Agent", element_active=True, run=lambda: None
        ),
        "agent-off": SimpleNamespace(
            element_type="Agent", element_active=False, run=lambda: None
        ),
    }
    owner.execution_plan = [
        {
            "step_id": "generators",
            "type": "element_cycle",
            "element_type": "Generator",
            "element_ids": None,
            "action": "run",
        },
        {
            "step_id": "agents",
            "type": "element_cycle",
            "element_type": "Agent",
            "element_ids": ["agent-1", "agent-2", "agent-2", "agent-off"],
            "action": "run",
        },
    ]

    roster = owner._build_decision_point_progress_roster(3)

    assert roster == {
        "active_agents": 2,
        "agents_total": 3,
        "active_generators": 1,
        "work_total": 6,
    }
    assert owner._progress_dp_work_units["decision_point"] == 3


def test_runtime_emits_visible_current_only_after_validation() -> None:
    events: list[tuple[str, dict[str, object]]] = []
    owner = object.__new__(runtime.processor)
    owner.elements = {
        "inactive": SimpleNamespace(
            element_type="Agent", element_active=False, run=lambda: {"ok": True}
        ),
        "active": SimpleNamespace(
            element_type="Generator",
            element_active=True,
            run=lambda: {
                "ok": True,
                "tools_total": 0,
                "tools_allowed": 0,
                "tools_rejected": 0,
            },
        ),
    }
    active_identity = runtime._element_identity_key("active")
    owner._progress_dp_work_units = {
        "decision_point": 1,
        "cycles": {(1, 1): {active_identity: ("active", "active-unit")}},
    }
    owner.report_config = {"include_docking_results": True}
    owner._errors = []
    owner.conditional_scheduler = None
    owner._term = SimpleNamespace(
        info=lambda *_args, **_kwargs: None,
        debug=lambda *_args, **_kwargs: None,
        warn=lambda *_args, **_kwargs: None,
    )
    owner._trace_terminal = lambda event, **fields: events.append((event, fields))
    owner._notify_dashboard = lambda *_args, **_kwargs: None
    owner._emit_cycle_trace = lambda *_args, **_kwargs: None
    owner._inject_element_registry = lambda: {}
    owner._begin_reflection_ingestion_event = lambda **_kwargs: None
    owner._record_reflection_ingestion_event = lambda **_kwargs: {
        "recorded": False
    }
    owner._record_reflection_ingestion_failure = lambda **_kwargs: {
        "recorded": False
    }

    result = owner._step_element_cycle(
        {
            "step_id": "mixed",
            "type": "element_cycle",
            "element_type": None,
            "element_ids": ["inactive", "active"],
            "action": "run",
        },
        dp=1,
        tick=1,
        step_index=1,
    )

    processing_ids = [
        fields["element_id"]
        for event, fields in events
        if event == "element_processing_start"
    ]
    assert processing_ids == ["active"]
    assert any(
        event == "element_complete" and fields.get("element_id") == "inactive"
        for event, fields in events
    )
    assert any(
        event == "element_complete"
        and fields.get("element_id") == "active"
        and fields.get("work_unit_id") == "active-unit"
        for event, fields in events
    )
    assert result["element_results"]["inactive"]["error"] == "element_inactive"


def test_runtime_emits_skip_when_dynamic_future_work_becomes_inactive() -> None:
    events: list[tuple[str, dict[str, object]]] = []
    owner = object.__new__(runtime.processor)
    owner.elements = {
        "agent-1": SimpleNamespace(element_type="Agent", element_active=False)
    }
    identity = runtime._element_identity_key("agent-1")
    owner._progress_dp_work_units = {
        "decision_point": 1,
        "cycles": {(2, 1): {identity: ("agent-1", "future-unit")}},
    }
    owner.report_config = {"include_docking_results": True}
    owner._term = SimpleNamespace(
        info=lambda *_args, **_kwargs: None,
        debug=lambda *_args, **_kwargs: None,
        warn=lambda *_args, **_kwargs: None,
    )
    owner._trace_terminal = lambda event, **fields: events.append((event, fields))
    owner._emit_cycle_trace = lambda *_args, **_kwargs: None
    owner._inject_element_registry = lambda: {}

    result = owner._step_element_cycle(
        {
            "step_id": "agents",
            "type": "element_cycle",
            "element_type": "Agent",
            "element_ids": None,
            "action": "run",
        },
        dp=1,
        tick=2,
        step_index=1,
    )

    assert result["element_ids"] == []
    assert any(
        event == "element_skipped"
        and fields.get("element_id") == "agent-1"
        and fields.get("work_unit_id") == "future-unit"
        for event, fields in events
    )


def test_terminal_log_parser_whitelists_and_unquotes_fields() -> None:
    parsed = parse_terminal_progress_line(
        "[SIM] INFO  event=element_start dp=2 step_index=4 "
        "element_id='agent 12 <x>'",
        source_log_offset=88,
    )

    assert parsed == {
        "event": "element_start",
        "fields": {
            "dp": "2",
            "step_index": "4",
            "element_id": "agent 12 <x>",
        },
        "source_log_offset": 88,
    }
    assert (
        parse_terminal_progress_line(
            "[SIM] INFO event=llm_start element=agent-1",
            source_log_offset=99,
        )
        is None
    )
    assert parse_terminal_progress_line(
        "[SIM] INFO  event=dp_roster dp=3 active_agents=2 "
        "agents_total=20 active_generators=1 work_total=3",
        source_log_offset=120,
    ) == {
        "event": "dp_roster",
        "fields": {
            "dp": "3",
            "active_agents": "2",
            "agents_total": "20",
            "active_generators": "1",
            "work_total": "3",
        },
        "source_log_offset": 120,
    }


def _store(tmp_path: Path) -> SimulationRunStore:
    store = SimulationRunStore(tmp_path / "attempt")
    state = _state()
    payload = {
        "schema_version": "simulation_worker_input.v1",
        "attempt_id": state.attempt_id,
        "project_id": state.project_id,
        "run_id": state.run_id,
        "worker_instance_id": state.worker_instance_id,
        "repo_root": str(tmp_path / "repo"),
        "runtime_root": str(tmp_path / "runtime"),
        "created_at": utc_now_iso(),
        "retries_attempt_id": None,
        "step_0_plan": _plan(),
    }
    fingerprint = store.create_input(payload)
    state_payload = state.to_dict()
    state_payload["input_fingerprint"] = fingerprint
    store.create_state(SimulationRunState.from_dict(state_payload))
    return store


def test_progress_snapshot_round_trips_for_fresh_session(tmp_path: Path) -> None:
    store = _store(tmp_path)
    state = store.read_state()
    context = build_progress_context(_plan())
    initial = initial_progress_snapshot(state, context)
    written = store.mutate_progress_snapshot(
        initial,
        lambda snapshot: advance_progress_phase(snapshot, "preparing_output"),
    )

    reopened = SimulationRunStore(store.run_dir).read_progress_snapshot()

    assert reopened == written
    assert reopened is not None
    assert reopened.schema_version == "simulation_progress_snapshot.v2"
    assert reopened.active_minor_key == "preparing.protect_output"


def test_v1_progress_snapshot_remains_readable_without_relabeling_positions() -> None:
    context = build_progress_context(_plan())
    current = initial_progress_snapshot(_state(), context)
    legacy_payload = {
        **current.to_dict(),
        "schema_version": "simulation_progress_snapshot.v1",
        "agent_position": 19,
        "agent_total": 20,
        "generator_position": 1,
        "generator_total": 1,
    }
    for key in (
        "active_agents_at_dp",
        "agents_total",
        "active_generators_at_dp",
        "dp_work_completed",
        "dp_work_total",
        "completed_dp_work_unit_keys",
        "excluded_dp_work_unit_keys",
    ):
        legacy_payload.pop(key, None)

    restored = current.from_dict(legacy_payload)

    assert restored.schema_version == "simulation_progress_snapshot.v1"
    assert restored.agent_position == 19
    assert restored.has_authoritative_dp_metrics is False
    assert restored.decision_point_progress_percent is None
    assert restored.to_dict() == legacy_payload


def test_run_view_exposes_snapshot_after_fresh_session_reconnect(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    state = store.read_state()
    context = build_progress_context(_plan())
    initial = initial_progress_snapshot(state, context)
    written = store.mutate_progress_snapshot(
        initial,
        lambda snapshot: advance_progress_phase(snapshot, "preparing_output"),
    )
    runtime_root = tmp_path / "runtime"
    target = (
        runtime_root
        / "simulation_headless"
        / state.project_id
        / "runtime"
        / "runs"
        / state.attempt_id
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    store.run_dir.rename(target)

    view = api.read_simulation_run_view(
        runtime_root,
        state.project_id,
        state.attempt_id,
    )

    assert view.progress_snapshot == written


def test_cancel_command_moves_durable_card_to_cancelling(tmp_path: Path) -> None:
    store = _store(tmp_path)
    state = store.read_state()
    context = build_progress_context(_plan())
    store.mutate_progress_snapshot(
        initial_progress_snapshot(state, context),
        lambda snapshot: snapshot,
    )
    runtime_root = tmp_path / "runtime"
    target = (
        runtime_root
        / "simulation_headless"
        / state.project_id
        / "runtime"
        / "runs"
        / state.attempt_id
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    store.run_dir.rename(target)

    assert api.request_simulation_cancel(
        runtime_root,
        state.project_id,
        state.attempt_id,
    ) is True

    reopened = SimulationRunStore(target)
    assert reopened.read_state().status == "cancelling"
    progress = reopened.read_progress_snapshot()
    assert progress is not None
    assert progress.phase == "cancelling"


def test_existing_v1_attempt_remains_cancellable_without_schema_rewrite(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    state = store.read_state()
    context = build_progress_context(_plan())
    legacy = replace(
        initial_progress_snapshot(state, context),
        schema_version="simulation_progress_snapshot.v1",
        agent_position=1,
        agent_total=3,
        generator_position=1,
        generator_total=1,
    )
    store.mutate_progress_snapshot(legacy, lambda snapshot: snapshot)
    runtime_root = tmp_path / "runtime"
    target = (
        runtime_root
        / "simulation_headless"
        / state.project_id
        / "runtime"
        / "runs"
        / state.attempt_id
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    store.run_dir.rename(target)

    assert api.request_simulation_cancel(
        runtime_root,
        state.project_id,
        state.attempt_id,
    ) is True

    progress = SimulationRunStore(target).read_progress_snapshot()
    assert progress is not None
    assert progress.phase == "cancelling"
    assert progress.schema_version == "simulation_progress_snapshot.v1"
    assert progress.agent_position == 1


def test_log_observer_projects_existing_worker_log_without_controlling_run(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    store.worker_log_path.write_text(
        "\n".join(
            (
                "worker diagnostic ignored",
                "[SIM] INFO  event=dp_start dp=1",
                "[SIM] INFO  event=dp_roster dp=1 active_agents=2 agents_total=2 active_generators=1 work_total=4",
                "[SIM] INFO  event=cycle_start step_id=agent-cycle dp=1 tick=1 element_type=Agent targets=2",
                "[SIM] INFO  event=element_start dp=1 tick=1 step_id=agent-cycle step_index=2 element_id=agent-1 element_progress=1/2",
                "[SIM] INFO  event=element_processing_start dp=1 tick=1 step_id=agent-cycle step_index=2 element_id=agent-1 work_unit_id=agent-1-unit",
                "",
            )
        ),
        encoding="utf-8",
    )
    observer = SimulationLogProgressObserver(
        store,
        _plan(),
        detail_interval=0,
        poll_interval=0.01,
    )
    observer.start()
    deadline = time.monotonic() + 2
    snapshot = store.read_progress_snapshot()
    while (
        snapshot is None or snapshot.current_element is None
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
        snapshot = store.read_progress_snapshot()
    observer.stop()

    assert snapshot is not None
    assert snapshot.decision_point == 1
    assert snapshot.active_agents_at_dp == 2
    assert snapshot.agents_total == 2
    assert snapshot.dp_work_total == 4
    assert snapshot.current_element is not None
    assert snapshot.current_element.element_name == "Researcher"


def _resume_owner():
    owner = object.__new__(runtime.processor)
    owner.ticks_per_decision_point = 1
    owner.execution_plan = [
        {'type': 'element_cycle', 'action': 'run', 'element_ids': ['g'], 'element_type': 'Generator'},
        {'type': 'element_cycle', 'action': 'run', 'element_ids': ['a', 'b'], 'element_type': 'Agent'},
    ]
    owner.elements = {key: SimpleNamespace(element_type='Generator' if key == 'g' else 'Agent',
                                           element_active=True, run=lambda: None)
                      for key in ['g', 'a', 'b']}
    return owner


def _roster_snapshot(counts, owner):
    context = build_progress_context(_plan())
    snapshot = reduce_progress_event(initial_progress_snapshot(_state(), context), context,
                                     _event(1, 'dp_start', dp=1))
    return reduce_progress_event(snapshot, context,
        _event(2, 'dp_roster', dp=1, **counts, **owner._progress_restore_fields()))


def test_resume_uses_frozen_roster_and_durable_completions(tmp_path):
    from simulation_engine.continuation.controller import ContinuationController
    from tests.test_continuation_execution import owned
    from simulation_engine.continuation.codecs import decode_state, encode_state
    owner = _resume_owner()
    counts = owner._build_decision_point_progress_roster(1)
    # This is the actual typed checkpoint codec used by phase_results.
    saved = decode_state(encode_state({'counts': counts, 'units': owner._progress_dp_work_units}))
    with owned(tmp_path/'store.db') as store:
        for step, key, kind in [(1, 'g', 'generator'), (2, 'a', 'agent')]:
            store.commit_work_unit(ContinuationController.work_unit_id(1, 1, step, kind, key),
                dp=1, tick=1, step_index=step, element_type=kind, element_id=key, ordinal=1)
        for _ in range(3):
            resumed = _resume_owner()
            resumed.elements['a'].element_active = False  # budget exhaustion or temporary exit
            resumed._progress_dp_work_units = saved['units']
            resumed.continuation = SimpleNamespace(store=store, work_unit_id=ContinuationController.work_unit_id)
            resumed._progress_completed_keys = resumed._committed_progress_keys(1)
            snapshot = _roster_snapshot(saved['counts'], resumed)
            assert (snapshot.dp_work_completed, snapshot.dp_work_total) == (2, 3)
            assert snapshot.decision_point_progress_percent == 67
            assert snapshot.active_agents_at_dp == 2 and snapshot.active_generators_at_dp == 1
            assert snapshot.current_element is None
            resumed._record_progress_exclusion(next(iter(resumed._progress_completed_keys)))
            assert resumed._progress_dp_work_units['excluded_keys'] == []
            # Compare the next completion with an uninterrupted projection.
            key = resumed._progress_cycle_work_units(dp=1, tick=1, step_index=2)[runtime._element_identity_key('b')][1]
            context = build_progress_context(_plan())
            done = reduce_progress_event(snapshot, context, _event(3, 'element_complete', dp=1,
                                         element_id='b', work_unit_id=key))
            assert (done.dp_work_completed, done.dp_work_total) == (3, 3)
            assert done.decision_point_progress_percent == 100


def test_committed_mapping_preserves_ticks_steps_and_typed_ids(tmp_path):
    from simulation_engine.continuation.controller import ContinuationController
    from tests.test_continuation_execution import owned
    owner = _resume_owner()
    owner.ticks_per_decision_point = 2
    owner.elements = {i: SimpleNamespace(element_type='Agent', element_active=True, run=lambda: None)
                      for i in [1, '1']}
    owner.execution_plan = [dict(type='element_cycle', element_ids=[1, '1'], action='run') for _ in range(2)]
    assert owner._build_decision_point_progress_roster(1)['work_total'] == 8
    with owned(tmp_path/'store.db') as store:
        for tick, step, actor in [(1, 1, 1), (1, 2, '1'), (2, 1, '1')]:
            store.commit_work_unit(ContinuationController.work_unit_id(1, tick, step, 'agent', actor),
                dp=1, tick=tick, step_index=step, element_type='agent', element_id=actor, ordinal=1)
        owner.continuation = SimpleNamespace(store=store, work_unit_id=ContinuationController.work_unit_id)
        assert owner._committed_progress_keys(1) == {
            owner._progress_work_unit_id(tick=tick, step_index=step, element_id=actor)
            for tick, step, actor in [(1, 1, 1), (1, 2, '1'), (2, 1, '1')]}


def test_exclusions_survive_checkpoint_and_are_not_removed_twice():
    from simulation_engine.continuation.codecs import decode_state, encode_state
    owner = _resume_owner()
    counts = owner._build_decision_point_progress_roster(1)
    completed = owner._progress_cycle_work_units(dp=1, tick=1, step_index=1)[runtime._element_identity_key('g')][1]
    excluded = owner._progress_cycle_work_units(dp=1, tick=1, step_index=2)[runtime._element_identity_key('a')][1]
    owner._progress_completed_keys = {completed}
    owner._record_progress_exclusion(excluded)
    owner._record_progress_exclusion(excluded)
    saved = decode_state(encode_state(owner._progress_dp_work_units))
    owner._progress_dp_work_units = saved
    snapshot = _roster_snapshot(counts, owner)
    assert (snapshot.dp_work_completed, snapshot.dp_work_total) == (1, 2)
    duplicate = reduce_progress_event(snapshot, build_progress_context(_plan()),
        _event(3, 'element_skipped', dp=1, work_unit_id=excluded))
    assert (duplicate.dp_work_completed, duplicate.dp_work_total) == (1, 2)


def test_long_restore_keys_survive_real_terminal_logger():
    import io
    from simulation_engine.shared.terminal_logger import TerminalLogger
    owner = _resume_owner()
    owner._progress_dp_work_units = {'excluded_keys': [f'excluded-{i}' for i in range(40)]}
    owner._progress_completed_keys = {f'tick-1:step-1:{i:020d}' for i in range(160)}
    stream = io.StringIO()
    fields = owner._progress_restore_fields()
    assert all(len(str(v)) <= 240 for v in fields.values())
    TerminalLogger(stream=stream).info('dp_roster', dp=1, active_agents=200, agents_total=200,
                                     active_generators=1, work_total=201, **fields)
    event = parse_terminal_progress_line(stream.getvalue(), source_log_offset=10)
    context = build_progress_context(_plan())
    snapshot = reduce_progress_event(initial_progress_snapshot(_state(), context), context, _event(1, 'dp_start', dp=1))
    restored = reduce_progress_event(snapshot, context, event)
    assert restored.dp_work_completed == 160 and restored.dp_work_total == 161
    assert set(restored.completed_dp_work_unit_keys) == owner._progress_completed_keys


def test_old_checkpoint_metrics_are_unavailable():
    context = build_progress_context(_plan())
    snapshot = reduce_progress_event(initial_progress_snapshot(_state(), context), context,
                                     _event(1, 'dp_start', dp=1))
    snapshot = reduce_progress_event(snapshot, context, _event(2, 'dp_roster', dp=1, metrics_available=0))
    assert not snapshot.has_authoritative_dp_metrics
    assert snapshot.decision_point_progress_percent is None


def _commit_boundary_owner(events, *, action_fails, commit_fails):
    from simulation_engine.continuation.provider import StateIntegrityError
    owner = object.__new__(runtime.processor)
    def run():
        if action_fails:
            raise ValueError('offline action failed')
        return {'ok': True, 'tools_allowed': 0, 'tools_rejected': 0}
    owner.elements = {'g': SimpleNamespace(element_type='Generator', element_active=True, run=run)}
    owner._progress_dp_work_units = {'decision_point': 1, 'cycles': {
        (1, 1): {runtime._element_identity_key('g'): ('g', 'unit-g')}}}
    owner.report_config = {}; owner._errors = []; owner.conditional_scheduler = None
    owner._term = SimpleNamespace(**{name: lambda *a, **k: None for name in ['info', 'debug', 'warn']})
    owner._trace_terminal = lambda event, **fields: events.append((event, fields))
    owner._notify_dashboard = lambda *a, **k: None
    owner._emit_cycle_trace = lambda *a, **k: None
    owner._inject_element_registry = lambda: {}
    owner._begin_reflection_ingestion_event = lambda **k: None
    owner._record_reflection_ingestion_event = lambda **k: {'recorded': False}
    owner._record_reflection_ingestion_failure = lambda **k: {'recorded': False}
    owner._continuation_enter_work_unit = lambda **k: k
    owner._continuation_record_element_result = lambda *a, **k: None
    def commit(token):
        if commit_fails:
            raise StateIntegrityError('offline checkpoint failure')
        events.append(('durable_commit', {}))
    owner._continuation_exit_work_unit = commit
    return owner


def test_completion_is_after_checkpoint_in_success_and_error_branches():
    from simulation_engine.continuation.provider import StateIntegrityError
    import pytest
    for action_fails in [False, True]:
        for commit_fails in [False, True]:
            events = []
            owner = _commit_boundary_owner(events, action_fails=action_fails, commit_fails=commit_fails)
            step = {'step_id': 'run', 'type': 'element_cycle', 'element_ids': ['g'], 'action': 'run'}
            if commit_fails:
                with pytest.raises(StateIntegrityError):
                    owner._step_element_cycle(step, dp=1, tick=1, step_index=1)
                assert not any(e == 'element_complete' for e, _ in events)
            else:
                owner._step_element_cycle(step, dp=1, tick=1, step_index=1)
                names = [e for e, _ in events]
                assert names.index('durable_commit') < names.index('element_complete')


def test_non_continuation_keeps_completion_before_dashboard_callback():
    events = []
    owner = _commit_boundary_owner(events, action_fails=False, commit_fails=False)
    owner._continuation_enter_work_unit = lambda **k: None
    owner._continuation_exit_work_unit = lambda token: None
    owner._notify_dashboard = lambda name, *a, **k: events.append((name, {}))
    owner._step_element_cycle({'step_id': 'run', 'type': 'element_cycle',
                              'element_ids': ['g'], 'action': 'run'}, dp=1, tick=1, step_index=1)
    names = [e for e, _ in events]
    assert names.index('element_complete') < names.index('on_element_complete')


def test_storage_exception_cannot_emit_a_completion():
    import pytest
    events = []
    owner = _commit_boundary_owner(events, action_fails=False, commit_fails=False)
    def fail(token):
        raise OSError('offline storage unavailable')
    owner._continuation_exit_work_unit = fail
    with pytest.raises(OSError):
        owner._step_element_cycle({'step_id': 'run', 'type': 'element_cycle',
                                  'element_ids': ['g'], 'action': 'run'}, dp=1, tick=1, step_index=1)
    assert not any(e == 'element_complete' for e, _ in events)
