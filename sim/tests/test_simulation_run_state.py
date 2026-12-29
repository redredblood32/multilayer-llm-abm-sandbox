from __future__ import annotations

import ast
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from shared_ui.run_progress_panel import MinorStep, RunProgressView, run_progress_view_html
from simulation_engine.contracts.contract import simulation_engine_stage_paths
from simulation_engine.headless.models import (
    SimulationProgressElement,
    SimulationProgressSnapshot,
)
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime


def _state_path(repo_root: Path, run_id: str) -> Path:
    return (
        simulation_engine_stage_paths(repo_root, run_id).raw_dir
        / "run_state.json"
    )


def _interface_function(name: str) -> ast.FunctionDef:
    interface_path = (
        Path(__file__).resolve().parents[1]
        / "simulation_engine"
        / "interface_designs"
        / "interface_v0.0004_1.py"
    )
    tree = ast.parse(interface_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} was not found")


def _load_interface_reader(repo_root: Path):
    function = _interface_function("_read_simulation_run_state")
    namespace = {
        "PACKAGE_ROOT": repo_root,
        "datetime": datetime,
        "json": json,
        "re": re,
        "simulation_engine_stage_paths": simulation_engine_stage_paths,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), __file__, "exec"),
        namespace,
    )
    return namespace["_read_simulation_run_state"]


def _load_progress_view_builder():
    function = _interface_function("_simulation_run_progress_view")
    namespace = {
        "MinorStep": MinorStep,
        "RunProgressView": RunProgressView,
        "SimulationProgressSnapshot": SimulationProgressSnapshot,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), __file__, "exec"),
        namespace,
    )
    return namespace["_simulation_run_progress_view"]


class _RunSectionStreamlitStub:
    def __init__(self, *, clicked_label: str | None = None) -> None:
        self.session_state: dict[str, object] = {}
        self.clicked_label = clicked_label
        self.buttons: list[tuple[str, bool]] = []

    def divider(self) -> None:
        return None

    def subheader(self, _label: str) -> None:
        return None

    def button(self, label: str, **kwargs) -> bool:
        self.buttons.append((label, bool(kwargs.get("disabled", False))))
        return label == self.clicked_label

    def empty(self) -> object:
        return object()


def _load_run_section(
    *,
    repo_root: Path,
    streamlit_stub: _RunSectionStreamlitStub,
    rendered: list[RunProgressView],
    issues: list[tuple[str, str, str]],
    processor_calls: list[object],
):
    reader = _load_interface_reader(repo_root)
    build_view = _load_progress_view_builder()
    function = _interface_function("_render_run_section")
    namespace = {
        "st": streamlit_stub,
        "_simulation_run_readiness": lambda: SimpleNamespace(ready=True),
        "_ensure_active_run_id": lambda: "run_race",
        "_read_simulation_run_state": reader,
        "_render_simulation_readiness": lambda _readiness: None,
        "render_issue": lambda level, title, guidance: issues.append(
            (level, title, guidance)
        ),
        "_run_simulation_from_ui": lambda host: processor_calls.append(host),
        "_simulation_run_progress_view": build_view,
        "render_run_progress": lambda _host, view: rendered.append(view),
        "_simulation_run_terminal_copy": lambda *_args: ("blocked", "blocked"),
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), __file__, "exec"),
        namespace,
    )
    return namespace["_render_run_section"]


@pytest.mark.parametrize("status", ["running", "success", "error"])
def test_processor_writes_exact_atomic_run_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    monkeypatch.setattr(runtime, "_simulation_engine_repo_root", lambda: tmp_path)
    owner = SimpleNamespace(run_id="run_test")

    runtime.processor._write_run_state(owner, status)

    payload = json.loads(_state_path(tmp_path, "run_test").read_text("utf-8"))
    assert set(payload) == {"run_id", "status", "updated_at"}
    assert payload["run_id"] == "run_test"
    assert payload["status"] == status
    assert payload["updated_at"].endswith("Z")
    parsed = datetime.fromisoformat(f"{payload['updated_at'][:-1]}+00:00")
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0


def test_processor_rejects_invalid_run_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_simulation_engine_repo_root", lambda: tmp_path)
    owner = SimpleNamespace(run_id="run_test")

    with pytest.raises(ValueError, match="Unsupported simulation run state"):
        runtime.processor._write_run_state(owner, "finalizing")


def test_atomic_replace_failure_preserves_previous_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_simulation_engine_repo_root", lambda: tmp_path)
    owner = SimpleNamespace(run_id="run_test")
    runtime.processor._write_run_state(owner, "running")
    path = _state_path(tmp_path, "run_test")
    original = path.read_bytes()

    def fail_replace(_source, _target) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(runtime.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        runtime.processor._write_run_state(owner, "success")

    assert path.read_bytes() == original
    assert list(path.parent.glob(f".{path.name}.*.tmp")) == []


def _bare_runtime_processor(events: list[tuple[str, object]]):
    owner = object.__new__(runtime.processor)
    owner.run_id = "run_lifecycle"
    owner.decision_points = 0
    owner.ticks_per_decision_point = 1
    owner.execution_plan = []
    owner.report_config = {"include_abm_snapshots": False}
    owner.seed = 42
    owner._initialized = True
    owner.abm = None
    owner.network_obj = None
    owner._lifecycle_events = []
    owner._plugins_used = set()
    owner._errors = []
    owner._step_0_plan = {}
    owner._write_run_state = lambda status: events.append(("state", status))
    owner._trace_terminal = lambda event, **fields: events.append(("trace", event))
    owner._persist_step_0_plan_artifacts = lambda: events.append(("plan", None))
    owner._persist_run_report_artifacts = (
        lambda report: events.append(("report", report["status"]))
    )
    owner._notify_dashboard = lambda *args, **kwargs: None
    owner._finalize_reflection_ingestion = lambda status: {"status": status}
    owner._record_error = lambda **kwargs: owner._errors.append(dict(kwargs))
    return owner


def test_processor_lifecycle_writes_report_before_success_state() -> None:
    events: list[tuple[str, object]] = []
    owner = _bare_runtime_processor(events)

    report = runtime.processor.run(owner)

    assert report["status"] == "success"
    assert events.index(("state", "running")) < events.index(("plan", None))
    assert events.index(("report", "success")) < events.index(
        ("state", "success")
    )


def test_initial_state_failure_prevents_simulation_work() -> None:
    events: list[tuple[str, object]] = []
    owner = _bare_runtime_processor(events)

    def fail_running(status: str) -> None:
        events.append(("state", status))
        raise OSError("state unavailable")

    owner._write_run_state = fail_running

    with pytest.raises(OSError, match="state unavailable"):
        runtime.processor.run(owner)

    assert events == [("state", "running")]


def test_terminal_state_failure_does_not_replace_success() -> None:
    events: list[tuple[str, object]] = []
    owner = _bare_runtime_processor(events)

    def fail_success(status: str) -> None:
        events.append(("state", status))
        if status == "success":
            raise OSError("terminal state unavailable")

    owner._write_run_state = fail_success

    report = runtime.processor.run(owner)

    assert report["status"] == "success"
    assert ("report", "success") in events
    assert ("state", "success") in events


def test_processor_failure_persists_report_before_error_state() -> None:
    events: list[tuple[str, object]] = []
    owner = _bare_runtime_processor(events)
    owner._initialized = False

    def fail_initialize():
        raise RuntimeError("simulation failed")

    owner.initialize = fail_initialize

    with pytest.raises(RuntimeError, match="simulation failed"):
        runtime.processor.run(owner)

    assert events.index(("report", "error")) < events.index(("state", "error"))


def test_terminal_state_failure_does_not_replace_execution_error() -> None:
    events: list[tuple[str, object]] = []
    owner = _bare_runtime_processor(events)
    owner._initialized = False

    def fail_initialize():
        raise RuntimeError("original simulation failure")

    def fail_error_state(status: str) -> None:
        events.append(("state", status))
        if status == "error":
            raise OSError("terminal state unavailable")

    owner.initialize = fail_initialize
    owner._write_run_state = fail_error_state

    with pytest.raises(RuntimeError, match="original simulation failure"):
        runtime.processor.run(owner)

    assert events.index(("report", "error")) < events.index(("state", "error"))


def test_progress_views_use_one_shared_running_and_terminal_narrative() -> None:
    build_view = _load_progress_view_builder()

    running = build_view("running")
    assert running.active_only is False
    assert running.major_label == "Running simulation:"
    assert running.major_description == ""
    assert running.detail == ""
    assert running.detail_lines[-1] == "Decision point progression: —"
    assert tuple(step.label for step in running.minor_steps) == (
        "Prepare decision content",
        "Process decision point",
    )
    assert "mp-spinner" in run_progress_view_html(running)

    starting = build_view("starting")
    assert starting.major_label == "Preparing simulation"

    success = build_view("success")
    assert success.state == "success"
    assert "Simulation complete" in run_progress_view_html(success)

    error = build_view("error")
    assert error.state == "error"
    assert "Simulation stopped" in run_progress_view_html(error)


def test_running_progress_rows_are_nested_and_escaped() -> None:
    build_view = _load_progress_view_builder()
    snapshot = SimulationProgressSnapshot(
        attempt_id="simulation_attempt_test",
        worker_instance_id="worker-test",
        input_fingerprint="fingerprint",
        revision=4,
        phase="running",
        active_minor_key="running.process_dp",
        completed_minor_keys=("running.prepare_dp",),
        decision_point=2,
        decision_points_total=5,
        ticks_per_decision_point=1,
        agent_position=12,
        agent_total=40,
        generator_position=2,
        generator_total=3,
        active_elements=(
            SimulationProgressElement(
                element_type="Agent",
                element_name="Researcher <script>",
                element_id="agent_012&x",
            ),
        ),
        source_log_offset=120,
        updated_at="2026-08-26T00:00:00Z",
        active_agents_at_dp=12,
        agents_total=40,
        active_generators_at_dp=2,
        dp_work_completed=2,
        dp_work_total=3,
    )

    view = build_view("running", snapshot)
    rendered = run_progress_view_html(view)

    assert view.major_label == "Running simulation:"
    assert view.major_description == ""
    assert view.detail_lines == (
        "Decision point: 2/5",
        "Agents active at DP start: 12/40",
        "Generators active at DP start: 2",
        "Current element being processed: Researcher <script> : agent_012&x",
        "Decision point progression: 67%",
    )
    assert rendered.count('class="mp-detail"') == 5
    assert rendered.index("Process decision point") < rendered.index(
        "Decision point: 2/5"
    )
    assert "Researcher &lt;script&gt; : agent_012&amp;x" in rendered
    assert "Researcher <script>" not in rendered


def test_shared_progress_renderer_preserves_single_detail_behavior() -> None:
    view = RunProgressView(
        major_key="existing",
        major_label="Existing workflow",
        major_description="Existing description.",
        minor_steps=(MinorStep("existing.step", "Process existing work"),),
        active_minor_key="existing.step",
        completed_minor_keys=(),
        detail="Batch 2/5 & safe",
        state="running",
    )

    rendered = run_progress_view_html(view)

    assert rendered.count('class="mp-detail"') == 1
    assert "Batch 2/5 &amp; safe" in rendered


def test_completed_dp_shows_no_current_element_and_full_progress() -> None:
    build_view = _load_progress_view_builder()
    snapshot = SimulationProgressSnapshot(
        attempt_id="simulation_attempt_test",
        worker_instance_id="worker-test",
        input_fingerprint="fingerprint",
        revision=5,
        phase="running",
        active_minor_key="running.process_dp",
        completed_minor_keys=("running.prepare_dp",),
        decision_point=2,
        decision_points_total=5,
        ticks_per_decision_point=1,
        agent_position=40,
        agent_total=40,
        generator_position=3,
        generator_total=3,
        active_elements=(
            SimulationProgressElement("Agent", "Researcher", "agent_040"),
        ),
        source_log_offset=140,
        updated_at="2026-08-26T00:00:00Z",
        active_agents_at_dp=40,
        agents_total=40,
        active_generators_at_dp=3,
        dp_work_completed=43,
        dp_work_total=43,
    )
    completed_dp = replace(
        snapshot,
        active_elements=(),
    )

    view = build_view("running", completed_dp)

    assert view.detail_lines[3] == "Current element being processed: —"
    assert view.detail_lines[4] == "Decision point progression: 100%"


def test_v1_schedule_positions_are_not_presented_as_active_counts() -> None:
    build_view = _load_progress_view_builder()
    legacy = SimulationProgressSnapshot(
        attempt_id="simulation_attempt_legacy",
        worker_instance_id="worker-legacy",
        input_fingerprint="fingerprint",
        revision=8,
        phase="running",
        active_minor_key="running.process_dp",
        completed_minor_keys=("running.prepare_dp",),
        decision_point=3,
        decision_points_total=16,
        ticks_per_decision_point=1,
        agent_position=19,
        agent_total=20,
        generator_position=1,
        generator_total=1,
        active_elements=(SimulationProgressElement("Agent", "Citizen", "agent-11"),),
        source_log_offset=160,
        updated_at="2026-08-26T00:00:00Z",
        schema_version="simulation_progress_snapshot.v1",
    )

    view = build_view("running", legacy)

    assert view.detail_lines == (
        "Decision point: 3/16",
        "Agents active at DP start: —",
        "Generators active at DP start: —",
        "Current element being processed: —",
        "Decision point progression: —",
    )


def test_reported_dp3_renders_active_roster_not_schedule_position() -> None:
    build_view = _load_progress_view_builder()
    snapshot = SimulationProgressSnapshot(
        attempt_id="simulation_attempt_dp3",
        worker_instance_id="worker-dp3",
        input_fingerprint="fingerprint",
        revision=9,
        phase="running",
        active_minor_key="running.process_dp",
        completed_minor_keys=("running.prepare_dp",),
        decision_point=3,
        decision_points_total=16,
        ticks_per_decision_point=1,
        agent_position=0,
        agent_total=0,
        generator_position=0,
        generator_total=0,
        active_elements=(SimulationProgressElement("Agent", "Citizen", "agent-11"),),
        source_log_offset=170,
        updated_at="2026-08-26T00:00:00Z",
        active_agents_at_dp=2,
        agents_total=20,
        active_generators_at_dp=1,
        dp_work_completed=2,
        dp_work_total=3,
    )

    view = build_view("running", snapshot)

    assert view.detail_lines == (
        "Decision point: 3/16",
        "Agents active at DP start: 2/20",
        "Generators active at DP start: 1",
        "Current element being processed: Citizen : agent-11",
        "Decision point progression: 67%",
    )


def test_interface_uses_one_timed_headless_fragment() -> None:
    interface_path = (
        Path(__file__).resolve().parents[1]
        / "simulation_engine"
        / "interface_designs"
        / "interface_v0.0004_1.py"
    )
    source = interface_path.read_text(encoding="utf-8")
    assert "Process the frozen simulation plan one decision point at a time." not in source
    assert "Finalize decision point" not in source
    tree = ast.parse(source)
    timed_fragments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fragment"
        and any(
            keyword.arg == "run_every"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == 2.0
            for keyword in node.keywords
        )
    ]
    assert len(timed_fragments) == 1
    assert "_read_simulation_run_state" not in source
    assert "Refresh simulation status" not in source
    assert "Worker lifecycle ·" not in source
    assert "Verified health ·" not in source
    assert "Heartbeat ·" not in source
    assert "Cancellation requested" not in source


def test_interface_observation_is_owned_by_bottom_run_section() -> None:
    interface_path = (
        Path(__file__).resolve().parents[1]
        / "simulation_engine"
        / "interface_designs"
        / "interface_v0.0004_1.py"
    )
    source = interface_path.read_text(encoding="utf-8")
    manager = ast.get_source_segment(
        source,
        _interface_function("_render_simulation_project_manager"),
    )
    run_section = ast.get_source_segment(source, _interface_function("_render_run_section"))
    assert manager is not None and "_render_project_simulation_run" not in manager
    assert run_section is not None and "start_simulation_run" not in run_section
    assert "_run_simulation_from_ui" in run_section
    assert "_render_project_simulation_run" in run_section
    assert run_section.index('"Run Simulation"') < run_section.index(
        "_render_project_simulation_run"
    )
    assert "Run active · progress shown below" not in source
    assert "if st.session_state.is_network_locked and simulation_worker_active" not in source


def test_simulation_project_manager_does_not_rerun_on_run_state_transition() -> None:
    interface_path = (
        Path(__file__).resolve().parents[1]
        / "simulation_engine"
        / "interface_designs"
        / "interface_v0.0004_1.py"
    )
    source = interface_path.read_text(encoding="utf-8")
    manager = ast.get_source_segment(
        source,
        _interface_function("_render_simulation_project_manager"),
    )

    assert manager is not None
    assert "previous_run_active" not in manager
    assert "run_active !=" not in manager
