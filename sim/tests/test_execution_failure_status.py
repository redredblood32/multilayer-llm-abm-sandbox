from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation_engine.contracts.contract import (
    simulation_engine_run_report_path,
    simulation_engine_stage_paths,
    simulation_engine_step_0_plan_path,
)
from simulation_engine.headless.atomic_io import atomic_write_json
from simulation_engine.headless.runner import verify_success_output
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime


def _plan(
    execution_plan: list[object],
    *,
    elements: list[dict] | None = None,
    run_id: str = "execution-failure-test",
) -> dict:
    return {
        "elements": list(elements or []),
        "abm": {},
        "network": {},
        "lifecycle": {"rules": []},
        "run_config": {
            "run_id": run_id,
            "decision_points": 1,
            "ticks_per_decision_point": 1,
            "execution_plan": execution_plan,
            "reflection_ingestion": {"enabled": False},
            "report": {"include_abm_snapshots": False},
        },
    }


@pytest.mark.parametrize(
    ("execution_plan", "error_type", "message"),
    [
        (["not-a-step"], TypeError, "must be a step dictionary"),
        ([{"type": "unknown"}], ValueError, "Unsupported execution step type"),
        ([{"step_id": "  ", "type": "network_snapshot"}], ValueError, "step_id"),
        (
            [
                {"step_id": "same", "type": "network_snapshot"},
                {"step_id": " same ", "type": "network_snapshot"},
            ],
            ValueError,
            "Duplicate execution step_id",
        ),
        (
            [{"type": "element_cycle", "action": "run", "kwargs": []}],
            TypeError,
            "kwargs must be a dictionary",
        ),
        (
            [{"type": "plugin", "plugin_id": "  "}],
            ValueError,
            "plugin_id must be a non-empty string",
        ),
    ],
)
def test_invalid_execution_plans_fail_during_construction(
    execution_plan: list[object],
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        runtime.processor(_plan(execution_plan), llm=lambda *_args, **_kwargs: "{}")


def test_explicit_element_ids_are_matched_by_exact_type_and_value() -> None:
    elements = [
        {"id": 1, "type": "generator", "contract": None},
        {"id": "1", "type": "generator", "contract": None},
    ]
    processor_obj = runtime.processor(
        _plan(
            [
                {
                    "type": "element_cycle",
                    "action": "dock_and_send",
                    "element_ids": [1],
                }
            ],
            elements=elements,
        ),
        llm=lambda *_args, **_kwargs: "{}",
    )

    assert processor_obj.execution_plan[0]["step_id"] == "step_1"
    assert processor_obj.execution_plan[0]["element_ids"] == [1]

    with pytest.raises(ValueError, match="unknown typed element id"):
        runtime.processor(
            _plan(
                [
                    {
                        "type": "element_cycle",
                        "action": "dock_and_send",
                        "element_ids": ["1"],
                    }
                ],
                elements=[{"id": 1, "type": "generator", "contract": None}],
            ),
            llm=lambda *_args, **_kwargs: "{}",
        )


def _bare_tick_processor(execution_plan: list[dict]) -> runtime.processor:
    owner = object.__new__(runtime.processor)
    owner.execution_plan = execution_plan
    owner.elements = {}
    owner.abm = None
    owner.report_config = {"include_docking_results": True}
    owner._errors = []
    owner._plugins = {}
    owner._plugins_used = set()
    owner._term = SimpleNamespace(
        info=lambda *_args, **_kwargs: None,
        debug=lambda *_args, **_kwargs: None,
        warn=lambda *_args, **_kwargs: None,
    )
    owner._inject_element_registry = lambda: {}
    owner._trace_terminal = lambda *_args, **_kwargs: None
    owner._notify_dashboard = lambda *_args, **_kwargs: None
    owner._emit_cycle_trace = lambda *_args, **_kwargs: None
    owner._begin_reflection_ingestion_event = lambda **_kwargs: None
    owner._record_reflection_ingestion_event = lambda **_kwargs: {
        "recorded": False
    }
    owner._record_reflection_ingestion_failure = lambda **_kwargs: {
        "recorded": False
    }
    owner.conditional_scheduler = None
    return owner


def test_plugin_ok_false_propagates_through_step_and_tick() -> None:
    class FailingPlugin:
        def execute(self, **_kwargs) -> dict:
            return {"ok": False, "error": "plugin_declined"}

    owner = _bare_tick_processor(
        [{"step_id": "plugin_step", "type": "plugin", "plugin_id": "bad"}]
    )
    owner._plugins["bad"] = FailingPlugin()

    tick_report = runtime.processor._run_tick(owner, dp=1, tick=1)

    step_report = tick_report["steps"]["plugin_step"]
    assert step_report["ok"] is False
    assert step_report["failures"] == [
        {"scope": "step", "error": "plugin_declined"}
    ]
    assert tick_report["ok"] is False
    assert tick_report["tick_summary"]["failed_steps"] == 1
    assert tick_report["execution_failures"][0]["step_id"] == "plugin_step"


def test_lifecycle_inactive_element_remains_a_nonfatal_skip() -> None:
    owner = _bare_tick_processor([])
    owner.elements = {
        "inactive": SimpleNamespace(
            id="inactive",
            element_type="Agent",
            element_active=False,
        )
    }

    result = runtime.processor._step_element_cycle(
        owner,
        step={
            "step_id": "inactive_step",
            "type": "element_cycle",
            "element_ids": ["inactive"],
            "action": "dock_and_send",
        },
        dp=1,
        tick=1,
    )

    assert result["ok"] is True
    assert result["failures"] == []
    assert result["element_results"]["inactive"] == {
        "ok": False,
        "error": "element_inactive",
    }


def test_redacted_element_ok_false_still_fails_the_step() -> None:
    owner = _bare_tick_processor([])
    owner.report_config = {"include_docking_results": False}
    owner.elements = {
        "failing": SimpleNamespace(
            id="failing",
            element_type="Generator",
            element_active=True,
            run=lambda: {"ok": False, "error": "action_declined"},
        )
    }

    result = runtime.processor._step_element_cycle(
        owner,
        step={
            "step_id": "redacted_step",
            "type": "element_cycle",
            "element_ids": ["failing"],
            "action": "run",
        },
        dp=1,
        tick=1,
    )

    assert result["ok"] is False
    assert result["failures"] == [
        {
            "scope": "element",
            "element_id": "failing",
            "error": "action_declined",
        }
    ]
    assert "ok" not in result["element_results"]["failing"]


def test_required_initialization_ok_false_is_fatal() -> None:
    owner = object.__new__(runtime.processor)

    failures = runtime.processor._initialization_execution_failures(
        owner,
        {
            "materialized_network": {
                "ok": False,
                "error": "network_initialization_declined",
            },
            "reflection_ingestion": {
                "ok": False,
                "error": "diagnostic_write_failed",
            },
        },
    )

    assert failures == [
        {
            "scope": "initialization.materialized_network",
            "error": "network_initialization_declined",
        }
    ]


def test_conditional_child_execution_failure_is_fatal() -> None:
    owner = object.__new__(runtime.processor)
    owner.elements = {}
    owner.conditional_scheduler = SimpleNamespace(enabled=True)
    owner._conditional_match_accessors = lambda: SimpleNamespace()
    owner.conditional_scheduler.root_requests_after_execution = lambda **_kwargs: {
        "matches": [{"flow_id": "branch"}],
        "requests": [
            {
                "flow_id": "branch",
                "stage_index": 1,
                "element_id": "broken",
                "action": "dock_and_send",
            }
        ],
        "skips": [],
    }
    owner._execute_conditional_element_request = lambda **_kwargs: {
        "ok": False,
        "error": "missing_action:dock_and_send",
        "flow_id": "branch",
        "stage_index": 1,
        "element_id": "broken",
        "tools_allowed": 0,
        "tools_rejected": 0,
    }

    report = runtime.processor._run_conditional_execution_after_element(
        owner,
        element_id="source",
        element_obj=SimpleNamespace(element_type="Agent"),
        action="dock_and_send",
        action_result={},
        dp=1,
        tick=1,
        step_id="source_step",
        kwargs={},
        include_docking_results=True,
    )

    assert report["ok"] is False
    assert report["failures"][0]["error"] == "missing_action:dock_and_send"


def test_abm_and_network_explicit_failures_produce_failed_steps() -> None:
    owner = _bare_tick_processor([])
    owner.abm = SimpleNamespace(
        progress_ABM=lambda **_kwargs: {
            "ok": False,
            "error": "abm_declined",
            "pushed": {},
        }
    )
    owner._strip_lifecycle_managed_state_commands = lambda commands: (commands, [])
    owner._mirror_lifecycle_from_abm_state_commands = lambda **_kwargs: []
    abm_result = runtime.processor._step_abm_progress(
        owner,
        step={"step_id": "abm", "commands": {}},
        dp=1,
        tick=1,
    )

    owner.network_obj = SimpleNamespace(
        update_network_snapshot=lambda: {
            "ok": False,
            "error": "network_declined",
            "pushed": {},
        }
    )
    network_result = runtime.processor._step_network_snapshot(
        owner,
        step={"step_id": "network"},
        dp=1,
        tick=1,
    )

    assert abm_result["ok"] is False
    assert abm_result["failures"][0]["error"] == "abm_declined"
    assert network_result["ok"] is False
    assert network_result["failures"][0]["error"] == "network_declined"


def test_conditional_lifecycle_inactive_child_remains_nonfatal() -> None:
    owner = object.__new__(runtime.processor)
    owner.elements = {}
    owner.conditional_scheduler = SimpleNamespace(enabled=True)
    owner._conditional_match_accessors = lambda: SimpleNamespace()
    owner.conditional_scheduler.root_requests_after_execution = lambda **_kwargs: {
        "matches": [{"flow_id": "branch"}],
        "requests": [
            {
                "flow_id": "branch",
                "stage_index": 1,
                "element_id": "inactive",
                "action": "dock_and_send",
            }
        ],
        "skips": [],
    }
    owner._execute_conditional_element_request = lambda **_kwargs: {
        "ok": False,
        "error": "element_inactive",
        "flow_id": "branch",
        "stage_index": 1,
        "element_id": "inactive",
        "tools_allowed": 0,
        "tools_rejected": 0,
    }

    report = runtime.processor._run_conditional_execution_after_element(
        owner,
        element_id="source",
        element_obj=SimpleNamespace(element_type="Agent"),
        action="dock_and_send",
        action_result={},
        dp=1,
        tick=1,
        step_id="source_step",
        kwargs={},
        include_docking_results=True,
    )

    assert report["ok"] is True
    assert report["failures"] == []
    assert report["executions"][0]["error"] == "element_inactive"


def test_run_publishes_error_when_a_decision_point_contains_failures() -> None:
    events: list[tuple[str, object]] = []
    owner = object.__new__(runtime.processor)
    owner.run_id = "failed-run"
    owner.decision_points = 1
    owner.ticks_per_decision_point = 1
    owner.execution_plan = []
    owner.report_config = {"include_abm_snapshots": False}
    owner.seed = 9
    owner._initialized = True
    owner.abm = None
    owner.network_obj = None
    owner._lifecycle_events = []
    owner._plugins = {}
    owner._plugins_used = set()
    owner._errors = []
    owner._step_0_plan = {}
    owner._write_run_state = lambda status: events.append(("state", status))
    owner._trace_terminal = lambda *_args, **_kwargs: None
    owner._persist_step_0_plan_artifacts = lambda: {}
    owner._persist_run_report_artifacts = lambda report: events.append(
        ("report", report["status"])
    )
    owner._notify_dashboard = lambda *_args, **_kwargs: None
    owner._finalize_reflection_ingestion = lambda status: {"status": status}
    owner._run_decision_point = lambda dp: {
        "ok": False,
        "dp": dp,
        "ticks": {},
        "execution_failures": [
            {"scope": "element", "error": "element_execution_failed"}
        ],
        "dp_summary": {
            "ticks_run": 1,
            "total_tools_allowed": 0,
            "total_tools_rejected": 0,
        },
    }

    report = runtime.processor.run(owner)

    assert report["status"] == "error"
    assert report["run_summary"]["execution_failure_count"] == 1
    assert report["run_summary"]["reflection_ingestion"]["status"] == "error"
    assert events == [
        ("state", "running"),
        ("report", "error"),
        ("state", "error"),
    ]


def test_unregistered_plugin_is_rejected_before_run_state_is_written() -> None:
    processor_obj = runtime.processor(
        _plan([{"type": "plugin", "plugin_id": "missing"}]),
        llm=lambda *_args, **_kwargs: "{}",
    )
    states: list[str] = []
    processor_obj._write_run_state = states.append

    with pytest.raises(ValueError, match="not registered"):
        processor_obj.run()

    assert states == []


def test_forged_success_report_with_execution_failures_is_rejected(
    tmp_path: Path,
) -> None:
    plan = _plan([], run_id="forged-success")
    report = {
        "run_id": "forged-success",
        "status": "success",
        "decision_points": {
            "1": {
                "ok": False,
                "ticks": {},
            }
        },
        "run_summary": {
            "execution_failure_count": 1,
            "execution_failures": [
                {"scope": "step", "error": "silently_failed"}
            ],
        },
    }
    stage = simulation_engine_stage_paths(tmp_path, "forged-success")
    stage.raw_dir.mkdir(parents=True, exist_ok=True)
    stage.canonical_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(stage.raw_dir / "step_0_plan.json", plan)
    atomic_write_json(
        simulation_engine_step_0_plan_path(tmp_path, "forged-success"),
        plan,
    )
    atomic_write_json(stage.raw_dir / "run_report.json", report)
    atomic_write_json(
        simulation_engine_run_report_path(tmp_path, "forged-success"),
        report,
    )

    with pytest.raises(RuntimeError, match="contains execution failures"):
        verify_success_output(repo_root=tmp_path, step_0_plan=plan)
