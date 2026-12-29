"""Preview Run page: optional native seams, stacked and split monitoring.

The native ``_render_run_section``/``_render_split_run_section``/
``_render_project_simulation_run`` seams are exec'd standalone with fake
readers and recording stubs, so no worker is ever dispatched and no provider
is touched. One mounted journey proves the Preview host hands both columns of
its mounted [1, 3] split to the native seam. Original defaults stay unchanged.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from simulation_engine.interface_designs import dashboard_workflow_view as workflow

INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


class _RerunRequest(Exception):
    """The stubbed st.rerun(), mirroring Streamlit's rerun interruption."""


class _SessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


class _Column:
    def __init__(self, recorder, name):
        self._recorder = recorder
        self.name = name

    def __enter__(self):
        self._previous = self._recorder.context
        self._recorder.context = self.name
        return self

    def __exit__(self, *exc_info):
        self._recorder.context = self._previous
        return False


class _StreamlitStub:
    """Records element order and the column/container context per element."""

    def __init__(self):
        self.session_state = _SessionState()
        self.events = []
        self.button_calls = []
        self.columns_calls = []
        self.button_results = {}
        self.context = "root"

    def columns(self, spec, **kwargs):
        self.columns_calls.append((spec, kwargs.get("gap")))
        count = spec if isinstance(spec, int) else len(spec)
        return tuple(_Column(self, f"column[{index}]") for index in range(count))

    def button(self, label, **kwargs):
        self.button_calls.append((self.context, label, kwargs.get("key"),
                                  bool(kwargs.get("disabled", False))))
        self.events.append((self.context, "button", label))
        return self.button_results.get(kwargs.get("key"), False)

    def container(self, **kwargs):
        return _Column(self, f"container:{kwargs.get('key')}" if kwargs.get("key")
                       else "container")

    def subheader(self, text, **kwargs):
        self.events.append((self.context, "subheader", str(text)))

    def divider(self, **kwargs):
        self.events.append((self.context, "divider", ""))

    def caption(self, text, **kwargs):
        self.events.append((self.context, "caption", str(text)))

    def empty(self):
        self.events.append((self.context, "empty", ""))
        return SimpleNamespace(placeholder=True)

    def rerun(self, *args, **kwargs):
        raise _RerunRequest()


def _interface_function(name):
    source = INTERFACE_PATH.read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in the interface module")


def _keyword_only_defaults(function):
    names = [argument.arg for argument in function.args.kwonlyargs]
    values = [ast.literal_eval(default) if default is not None else None
              for default in function.args.kw_defaults]
    return dict(zip(names, values))


def _view(*, is_terminal, status, finalization_available=False,
          attempt="attempt-1", result=None):
    return SimpleNamespace(
        state=SimpleNamespace(attempt_id=attempt, is_terminal=is_terminal,
                              status=status),
        progress_snapshot={"step": 1},
        result=result or {},
        finalization_available=finalization_available,
    )


def _run_section(stub, *, reader=None, readiness=None, with_project=True, project_run=None,
                 **kwargs):
    """Exec the native run section and render it with recorded seam calls."""
    if with_project:
        stub.session_state.setdefault("active_simulation_project_id", "proj-1")
    namespace = {
        "st": stub,
        "Any": Any,
        "ACTIVE_SIMULATION_PROJECT_KEY": "active_simulation_project_id",
        "ARTIFACT_REPOSITORY": SimpleNamespace(runtime_root="runtime-root"),
        "render_token_usage": lambda *args, **kwargs: None,
        "render_run_operations": lambda *args, **kwargs: None,
        "_simulation_run_readiness": readiness or (lambda: SimpleNamespace(ready=True)),
        "_read_project_simulation_view": reader or (lambda project_id: None),
        "_simulation_run_is_nonterminal": lambda view: (
            view is not None and not view.state.is_terminal),
        "_render_simulation_readiness": lambda report: stub.events.append(
            (stub.context, "readiness", report.headline)),
        "_run_simulation_from_ui": lambda host:
            stub.events.append((stub.context, "dispatch", "")) or None,
        "_render_project_simulation_run": project_run or (lambda *args, **received:
            stub.events.append((stub.context, "project-run",
                                f"stacked={bool(received.get('stacked_monitoring'))}"))),
        "render_issue": lambda level, title, guidance: stub.events.append(
            (stub.context, "issue", title)),
        "_simulation_run_terminal_copy": lambda *args: ("blocked", "blocked"),
        "logger": SimpleNamespace(exception=lambda *args, **kwargs: None),
    }
    functions = [_interface_function("_render_run_section"),
                 _interface_function("_render_split_run_section")]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "run-section", "exec"),
         namespace)
    namespace["_render_run_section"](**kwargs)


def _project_run(stub, view, **kwargs):
    """Exec the native project run panel and render it with recorded calls."""
    namespace = {
        "st": stub,
        "Any": Any,
        "Callable": Callable,
        "SimulationRunView": object,
        "ARTIFACT_REPOSITORY": SimpleNamespace(runtime_root="runtime-root"),
        "PACKAGE_ROOT": "package-root",
        "_read_project_simulation_view": lambda project_id: view,
        "_render_simulation_live_fragment": lambda project_id, attempt_id, split_controls=False:
            stub.events.append((stub.context, "live-fragment",
                                attempt_id + (" split" if split_controls else ""))),
        "_hydrate_completed_simulation_report": lambda project_id, hydrated:
            stub.events.append((stub.context, "hydrate", hydrated.state.attempt_id)),
        "render_run_progress": lambda host, progress_view:
            stub.events.append((stub.context, "progress", str(progress_view))),
        "_simulation_run_progress_view": lambda *args, **kwargs: "progress-view",
        "_project_relative_artifact_label": lambda path: str(path),
        "_render_simulation_downloads": lambda project_id, rendered:
            stub.events.append((stub.context, "downloads", rendered.state.attempt_id)),
        "render_response_preview": lambda runtime_root, project_id, attempt_id, *, live,
                                          include_input=False:
            stub.events.append((stub.context, "inputs+responses" if include_input
                                else "responses", f"live={live}")),
        "render_token_usage": lambda continuation, *, attempt_id, live, **kwargs:
            stub.events.append((stub.context, "usage", f"live={live}")),
        "retry_simulation_finalization": lambda *args: "linked-finalizer",
        "retry_simulation_run": lambda *args, **kwargs: "retried-attempt",
        "read_run_preferences": lambda *args: SimpleNamespace(storage_root="chosen", watcher_enabled=True),
        "render_issue": lambda level, title, guidance: stub.events.append(
            (stub.context, "issue", title)),
        "logger": SimpleNamespace(exception=lambda *args, **kwargs: None),
    }
    function = _interface_function("_render_project_simulation_run")
    exec(compile(ast.Module(body=[function], type_ignores=[]), "project-run", "exec"),
         namespace)
    namespace["_render_project_simulation_run"]("proj-1", **kwargs)


def _kinds(stub):
    return [kind for _, kind, _ in stub.events]


# --- Native seam defaults keep the Original layout --------------------------


def test_native_seam_defaults_keep_original_layout_unchanged():
    assert _keyword_only_defaults(_interface_function("_render_run_section")) == {
        "launch_controls_container": None,
        "stacked_monitoring": False,
        "monitoring_container": None,
    }
    assert _keyword_only_defaults(
        _interface_function("_render_project_simulation_run")) == {
        "initial_view": None,
        "stacked_monitoring": False,
        "controls_container": None,
        "output_container": None,
        "progress_host": None,
        "render_launch": None,
    }


def test_original_default_run_section_keeps_inline_launch_and_unstacked_monitoring():
    stub = _StreamlitStub()
    durable = _view(is_terminal=True, status="completed")
    _run_section(stub, reader=lambda project_id: durable)
    assert stub.columns_calls == []
    assert ("root", "divider", "") in stub.events
    assert ("root", "subheader", "Run Simulation") in stub.events
    assert stub.button_calls == [("root", "Run Simulation", "run_simulation_btn", False)]
    assert ("container:simulation_run_status_host", "project-run", "stacked=False") in stub.events
    order = _kinds(stub)
    assert order.index("subheader") < order.index("button") < order.index("project-run")
    # Idle readiness renders no fabricated production output.
    assert not any(kind in ("progress", "responses", "live-fragment", "issue", "readiness")
                   for _, kind, _ in stub.events)


def test_idle_ready_section_renders_no_project_output():
    stub = _StreamlitStub()
    _run_section(stub)
    assert stub.button_calls == [("root", "Run Simulation", "run_simulation_btn", False)]
    assert not any(kind in ("project-run", "readiness", "progress", "responses", "issue")
                   for _, kind, _ in stub.events)


def test_preview_seam_hosts_launch_controls_and_forwards_stacked_flag():
    stub = _StreamlitStub()
    controls_host = _Column(stub, "controls-column")
    durable = _view(is_terminal=True, status="completed")
    _run_section(stub, reader=lambda project_id: durable,
                 launch_controls_container=controls_host, stacked_monitoring=True)
    assert ("controls-column", "divider", "") in stub.events
    assert ("controls-column", "subheader", "Run Simulation") in stub.events
    assert stub.button_calls == [
        ("controls-column", "Run Simulation", "run_simulation_btn", False)]
    assert ("container:simulation_run_status_host", "project-run", "stacked=True") in stub.events
    assert not any(context == "root" and kind in ("divider", "subheader", "button")
                   for context, kind, _ in stub.events)


# --- Native run guards stay intact under both presentations -----------------


def test_idle_without_project_disables_launch_without_production_output():
    stub = _StreamlitStub()
    _run_section(stub, with_project=False)
    assert stub.button_calls == [("root", "Run Simulation", "run_simulation_btn", True)]
    assert not any(kind in ("project-run", "readiness", "progress", "responses")
                   for _, kind, _ in stub.events)


def test_unready_idle_shows_native_readiness_and_disables_launch():
    stub = _StreamlitStub()
    _run_section(stub, readiness=lambda: SimpleNamespace(ready=False,
                                                         headline="Needs attention · x"))
    assert stub.button_calls[0][3] is True
    assert ("container:simulation_run_status_host", "readiness",
            "Needs attention · x") in stub.events
    assert not any(kind == "project-run" for _, kind, _ in stub.events)


def test_active_run_disables_launch_and_keeps_monitoring_in_status_host():
    stub = _StreamlitStub()
    _run_section(stub, reader=lambda project_id: _view(is_terminal=False, status="running"))
    assert stub.button_calls[0][3] is True
    assert ("container:simulation_run_status_host", "project-run", "stacked=False") in stub.events
    assert not any(kind == "readiness" for _, kind, _ in stub.events)


def test_unreadable_run_state_blocks_launch_without_fake_output():
    stub = _StreamlitStub()

    def broken_reader(project_id):
        raise RuntimeError("unreadable worker state")

    _run_section(stub, reader=broken_reader)
    assert stub.button_calls[0][3] is True
    assert ("container:simulation_run_status_host", "issue",
            "Simulation status unavailable") in stub.events
    assert not any(kind in ("project-run", "readiness", "responses", "progress")
                   for _, kind, _ in stub.events)


# --- Stacked monitoring renders controls above responses --------------------


def test_stacked_running_renders_live_monitoring_above_responses():
    stub = _StreamlitStub()
    _project_run(stub, _view(is_terminal=False, status="running"), stacked_monitoring=True)
    assert stub.columns_calls == []
    kinds = _kinds(stub)
    assert kinds.index("live-fragment") < kinds.index("responses")
    assert ("root", "responses", "live=True") in stub.events


def test_stacked_completed_renders_progress_and_downloads_above_responses():
    stub = _StreamlitStub()
    view = _view(is_terminal=True, status="completed",
                 result={"paths": {"canonical_run_report": "saved/report.json"}})
    _project_run(stub, view, stacked_monitoring=True)
    assert stub.columns_calls == []
    kinds = _kinds(stub)
    assert kinds == ["hydrate", "empty", "progress", "caption", "downloads", "responses"]
    assert ("root", "responses", "live=False") in stub.events


def test_stacked_error_with_finalization_still_renders_responses():
    stub = _StreamlitStub()
    _project_run(stub, _view(is_terminal=True, status="error", finalization_available=True),
                 stacked_monitoring=True)
    kinds = _kinds(stub)
    # The finalization branch returns early; the response panel must follow.
    assert kinds == ["empty", "progress", "downloads", "button", "responses"]
    assert stub.button_calls == [("root", "Retry finalization",
                                  "finalize_simulation_attempt-1", False)]


def test_stacked_error_retry_offers_retry_and_responses():
    stub = _StreamlitStub()
    _project_run(stub, _view(is_terminal=True, status="error"), stacked_monitoring=True)
    kinds = _kinds(stub)
    assert kinds == ["empty", "progress", "downloads", "button", "responses"]
    assert stub.button_calls == [("root", "Retry Simulation",
                                  "retry_simulation_attempt-1", False)]


def test_stacked_retry_success_requests_rerun_with_linked_attempt():
    stub = _StreamlitStub()
    stub.button_results["retry_simulation_attempt-1"] = True
    with pytest.raises(_RerunRequest):
        _project_run(stub, _view(is_terminal=True, status="error"), stacked_monitoring=True)
    assert stub.session_state["simulation_headless_attempt_id"] == "retried-attempt"


@pytest.mark.parametrize("status,terminal", [("running", False), ("completed", True),
                                             ("error", True)])
def test_default_output_keeps_response_and_progress_side_by_side(status, terminal):
    stub = _StreamlitStub()
    view = _view(is_terminal=terminal, status=status,
                 finalization_available=(status == "error"))
    _project_run(stub, view)
    assert stub.columns_calls == [(2, "medium")]
    kinds = _kinds(stub)
    assert kinds[0] == "responses"
    # Response content mounts in the second column; progress stays in the first.
    assert ("column[1]", "responses", f"live={not terminal}") in stub.events
    first_control = next(kind for kind in kinds[1:]
                         if kind in ("live-fragment", "progress"))
    assert kinds.index("responses") < kinds.index(first_control)
    if status == "running":
        assert ("column[0]", "live-fragment", "attempt-1") in stub.events


def test_default_error_keeps_retry_buttons_after_response_panel():
    stub = _StreamlitStub()
    _project_run(stub, _view(is_terminal=True, status="error"))
    kinds = _kinds(stub)
    assert kinds.index("responses") < kinds.index("button")
    assert stub.button_calls == [("column[0]", "Retry Simulation",
                                  "retry_simulation_attempt-1", False)]


def test_absent_attempt_renders_nothing_even_when_stacked():
    stub = _StreamlitStub()
    _project_run(stub, None, stacked_monitoring=True)
    assert stub.events == [] and stub.columns_calls == []


# --- Preview host mount contract --------------------------------------------


def test_preview_run_workspace_mount_contract():
    source = Path(workflow.__file__).read_text(encoding="utf-8")
    assert "st.columns([1,3],gap='small')" in source
    assert "run_view(launch_controls_container=controls,monitoring_container=output)" in source
    assert "'preview_run_columns'" in source
    assert "simulation_preview_run" in source
    assert "Configuration overview" not in source
    assert "st.columns([4,5,4]" not in source


def test_preview_run_mount_hands_left_column_to_native_launch_seam(tmp_path):
    from tests.fragment_app_test import FragmentAppTest

    source = tmp_path / "preview_run_probe.py"
    source.write_text('''import streamlit as st
from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow

st.session_state.setdefault(shell.LAYOUT_KEY, 'Preview')
st.session_state.setdefault(shell.VIEW_KEY, 'Run')
st.session_state.setdefault(workflow.STAGE_KEY, 'Run')
# Run opens once every canonical lock and the provider are locked.
for lock in (*workflow.LOCKS, 'provider_locked'):
    st.session_state.setdefault(lock, True)
st.session_state.setdefault('probe', {'columns': None, 'controls': None,
                                      'monitoring': None})

_original_columns = st.columns
def probing_columns(spec=None, *args, **kwargs):
    columns = _original_columns(spec, *args, **kwargs)
    ratios = [spec] if isinstance(spec, int) else list(spec or ())
    probe = st.session_state.get('probe')
    if (ratios == [1, 3] and kwargs.get('gap') == 'small'
            and probe is not None and probe['columns'] is None):
        probe['columns'] = columns
    return columns
st.columns = probing_columns

def synchronize():
    pass

def probe_run_view(*, launch_controls_container=None, monitoring_container=None):
    probe = st.session_state['probe']
    probe['monitoring'] = monitoring_container
    probe['controls'] = launch_controls_container
    with launch_controls_container:
        st.markdown('<div id="probe-launch-controls"></div>',
                    unsafe_allow_html=True)
    with monitoring_container:
        st.markdown('<div id="probe-monitoring"></div>', unsafe_allow_html=True)

def render_workflow():
    workflow.render_workflow(synchronize=synchronize, execution_content=lambda: None,
                             run_view=probe_run_view)

# The streamlit module is process-global: restore it even if the journey fails,
# so no later mounted test observes this probe.
try:
    shell.render_layout_selector()
    shell.render_preview(toolbox=lambda: None, architecture=lambda: None,
        element=lambda: None, configuration=lambda: None, upstream_signature=lambda: (),
        workflow_view=render_workflow)
finally:
    st.columns = _original_columns
''')
    app = FragmentAppTest.from_file(source).run()
    assert not app.exception
    probe = app.session_state["probe"]
    assert probe["controls"] is not None
    assert probe["controls"] is probe["columns"][0]
    assert probe["monitoring"] is probe["columns"][1]
    markdowns = [str(element.value) for element in app.markdown]
    assert '<div id="probe-launch-controls"></div>' in markdowns
    assert '<div id="probe-monitoring"></div>' in markdowns
    # Run route retention: the loop lock keeps Run reachable and selected.
    assert app.session_state[workflow.VIEW_KEY] == "Run"
    assert app.session_state[workflow.STAGE_KEY] == "Run"


# --- Preview split: progress above every control; input/response + usage ----


def _split_project_run(stub):
    """Executes the real native project-run seam inside the split section."""
    def project_run(project_id, **received):
        _project_run(stub, received.pop("initial_view"), **received)
    return project_run


def _split(stub, **kwargs):
    controls, output = _Column(stub, "controls"), _Column(stub, "output")
    kwargs.setdefault("project_run", _split_project_run(stub))
    _run_section(stub, launch_controls_container=controls, monitoring_container=output,
                 **kwargs)


def _left(stub):
    return [(kind, value) for context, kind, value in stub.events
            if context in ("controls", "container:simulation_run_status_host")]


def _run_buttons(stub):
    return [call for call in stub.button_calls if call[2] == "run_simulation_btn"]


def test_split_ready_idle_renders_progress_section_above_one_enabled_run():
    stub = _StreamlitStub()
    _split(stub)
    assert _left(stub)[:2] == [("subheader", "Live progress"), ("empty", "")]
    assert _run_buttons(stub) == [("controls", "Run Simulation", "run_simulation_btn", False)]
    kinds = [kind for kind, _ in _left(stub)]
    assert kinds.index("empty") < kinds.index("button")
    assert not any(context == "output" for context, _, _ in stub.events)


def test_split_unready_shows_readiness_in_progress_area_and_disables_run():
    stub = _StreamlitStub()
    _split(stub, readiness=lambda: SimpleNamespace(ready=False, headline="Needs attention · x"))
    assert ("container:simulation_run_status_host", "readiness", "Needs attention · x") in stub.events
    assert _run_buttons(stub) == [("controls", "Run Simulation", "run_simulation_btn", True)]


def test_split_unreadable_state_reports_unavailable_and_disables_run():
    stub = _StreamlitStub()

    def broken(project_id):
        raise RuntimeError("unreadable")

    _split(stub, reader=broken)
    assert ("container:simulation_run_status_host", "issue",
            "Simulation status unavailable") in stub.events
    assert _run_buttons(stub) == [("controls", "Run Simulation", "run_simulation_btn", True)]


@pytest.mark.parametrize("status", ["running", "paused", "waiting_provider"])
def test_split_nonterminal_hands_controls_to_live_fragment_once(status):
    stub = _StreamlitStub()
    _split(stub, reader=lambda project_id: _view(is_terminal=False, status=status))
    # The live fragment owns progress, the disabled Run and run actions.
    assert ("controls", "live-fragment", "attempt-1 split") in stub.events
    assert _run_buttons(stub) == []
    assert ("output", "inputs+responses", "live=True") in stub.events
    assert ("output", "usage", "live=True") in stub.events
    output = [kind for context, kind, _ in stub.events if context == "output"]
    assert output == ["inputs+responses", "usage"]


def test_split_completed_orders_progress_run_then_downloads():
    stub = _StreamlitStub()
    view = _view(is_terminal=True, status="completed",
                 result={"paths": {"canonical_run_report": "saved/report.json"}})
    _split(stub, reader=lambda project_id: view)
    left = [kind for kind, _ in _left(stub)]
    assert left == ["subheader", "empty", "hydrate", "progress", "caption",
                    "subheader", "button", "downloads"]
    assert _run_buttons(stub) == [("controls", "Run Simulation", "run_simulation_btn", False)]
    assert [kind for context, kind, _ in stub.events if context == "output"] == [
        "inputs+responses", "usage"]
    assert ("output", "usage", "live=False") in stub.events


@pytest.mark.parametrize("finalization,label", [(False, "Retry Simulation"),
                                                (True, "Retry finalization")])
def test_split_error_renders_each_control_once_in_left_column(finalization, label):
    stub = _StreamlitStub()
    view = _view(is_terminal=True, status="error", finalization_available=finalization)
    _split(stub, reader=lambda project_id: view)
    assert [call[1] for call in stub.button_calls] == ["Run Simulation", label]
    assert all(call[0] == "controls" for call in stub.button_calls)
    left = [kind for kind, _ in _left(stub)]
    assert left.index("progress") < left.index("button") < left.index("downloads")


def test_split_report_failure_still_offers_run_once():
    stub = _StreamlitStub()

    def project_run(project_id, **received):
        stub.events.append((stub.context, "issue", "Simulation report unavailable"))

    _split(stub, reader=lambda project_id: _view(is_terminal=True, status="completed"),
           project_run=project_run)
    assert _run_buttons(stub) == [("controls", "Run Simulation", "run_simulation_btn", False)]


def test_split_run_click_dispatches_through_native_launch_with_progress_host():
    stub = _StreamlitStub()
    stub.button_results["run_simulation_btn"] = True
    _split(stub)
    assert ("controls", "dispatch", "") in stub.events


def test_live_fragment_split_orders_progress_message_run_and_actions():
    stub = _StreamlitStub()
    stub.fragment = lambda *args, **kwargs: (lambda function: function)
    view = SimpleNamespace(
        state=SimpleNamespace(is_terminal=False, status="paused", phase="paused", revision=3,
                              error={"message": "Paused by request."}),
        progress_snapshot={}, continuation={"lineage_id": "l"}, cancel_submitted=False,
        operation=None)
    namespace = {
        "st": stub, "ARTIFACT_REPOSITORY": SimpleNamespace(runtime_root="root"),
        "PACKAGE_ROOT": "package", "_read_live_simulation_run_view": lambda *args: view,
        "read_monitoring_run": lambda *args: None,
        "read_watcher_control": lambda *args: None,
        "render_issue": lambda *args: stub.events.append((stub.context, "issue", args[1])),
        "render_run_progress": lambda host, progress: stub.events.append(
            (stub.context, "progress", "")),
        "_simulation_run_progress_view": lambda *args: "progress",
        "logger": SimpleNamespace(exception=lambda *args, **kwargs: None),
    }
    exec(compile(ast.Module(body=[_interface_function("_render_simulation_live_fragment")],
                            type_ignores=[]), "live", "exec"), namespace)
    namespace["_render_simulation_live_fragment"]("proj-1", "attempt-1", split_controls=True)
    assert [kind for _, kind, _ in stub.events] == [
        "empty", "progress", "caption", "subheader", "button", "button", "button"]
    assert [(call[1], call[3]) for call in stub.button_calls] == [
        ("Run Simulation", True), ("Continue Simulation", False), ("Cancel Simulation", False)]
    stub.events.clear(), stub.button_calls.clear()
    namespace["_render_simulation_live_fragment"]("proj-1", "attempt-1")
    assert [call[1] for call in stub.button_calls] == ["Continue Simulation", "Cancel Simulation"]
