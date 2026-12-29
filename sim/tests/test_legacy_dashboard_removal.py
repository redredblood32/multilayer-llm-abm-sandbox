from __future__ import annotations

import ast
import datetime
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class _SessionState(dict):
    def __getattr__(self, name: str):
        return self[name]

    def __setattr__(self, name: str, value) -> None:
        self[name] = value


class _StreamlitStub:
    def __init__(self) -> None:
        self.session_state = _SessionState()
        self.session_state["active_simulation_project_id"] = "project-test"


class LegacyDashboardRemovalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.interface_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        cls.interface_source = cls.interface_path.read_text(encoding="utf-8")
        cls.interface_tree = ast.parse(cls.interface_source)

    @classmethod
    def _function(cls, name: str) -> ast.FunctionDef:
        for node in cls.interface_tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        raise AssertionError(f"Function {name!r} was not found")

    @classmethod
    def _load_run_function(
        cls,
        *,
        streamlit_stub: _StreamlitStub,
        start_function,
        ready: bool = True,
    ):
        run_function = cls._function("_run_simulation_from_ui")
        module = ast.Module(body=[run_function], type_ignores=[])
        namespace = {
            "build_step_0_plan": lambda: {
                "elements": [],
                "abm": {},
                "network": {},
                "run_config": {"run_id": "test-run"},
            },
            "datetime": datetime.datetime,
            "st": streamlit_stub,
            "_simulation_run_is_ready": lambda: ready,
            "start_simulation_run": start_function,
            "ARTIFACT_REPOSITORY": SimpleNamespace(
                runtime_root=Path("/runtime"),
                save=lambda *a, **k: SimpleNamespace(artifact_id="test-design", path=Path("/runtime/design")),
            ),
            "_serialize_simulation_design_artifact": lambda: SimpleNamespace(status="ready", source_run_id="test-run"),
            "_default_run_artifact_name": lambda: "test settings",
            "_set_simulation_project_notice": lambda *a, **k: None,
            "render_issue": lambda *a, **k: None,
            "read_run_preferences": lambda *a: SimpleNamespace(storage_root=Path("/runtime"), watcher_enabled=False),
            "PACKAGE_ROOT": Path("/repo/sim"),
            "ACTIVE_SIMULATION_PROJECT_KEY": "active_simulation_project_id",
            "logger": SimpleNamespace(exception=lambda *_args, **_kwargs: None),
            "render_run_progress": lambda *_args, **_kwargs: None,
            "_simulation_run_progress_view": lambda _status: None,
        }
        exec(compile(module, str(cls.interface_path), "exec"), namespace)
        return namespace["_run_simulation_from_ui"]

    def test_legacy_dashboard_and_playback_are_removed(self) -> None:
        dashboard_path = self.interface_path.with_name("live_dashboard.py")
        self.assertFalse(dashboard_path.exists())

        removed_identifiers = (
            "live_dashboard",
            "post_run_playback",
            "Post-Run Simulation Playback",
            "build_post_run_playback_frames",
        )
        for identifier in removed_identifiers:
            self.assertNotIn(identifier, self.interface_source)

    def test_run_uses_shared_progress_host_and_preserves_reflection_inputs(self) -> None:
        run_function = self._function("_run_simulation_from_ui")
        self.assertEqual(
            [argument.arg for argument in run_function.args.args],
            ["progress_host"],
        )

        spinner_calls = [
            call
            for call in ast.walk(run_function)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "spinner"
        ]
        self.assertEqual(spinner_calls, [])

        run_source = ast.get_source_segment(
            self.interface_source,
            run_function,
        )
        self.assertIsNotNone(run_source)
        self.assertIn("render_run_progress", run_source)
        self.assertIn("simulation_last_step_0_plan", run_source)
        self.assertIn("simulation_last_run_report", run_source)

    def test_run_section_is_launch_only(self) -> None:
        render_function = self._function("_render_run_section")
        render_source = ast.get_source_segment(
            self.interface_source,
            render_function,
        )
        self.assertIsNotNone(render_source)

        self.assertIn("_run_simulation_from_ui(progress_host)", render_source)
        self.assertIn("_read_project_simulation_view", render_source)
        self.assertNotIn("_read_simulation_run_state", render_source)
        self.assertNotIn("processor", render_source)

    def test_terminal_copy_distinguishes_outcome_categories(self) -> None:
        terminal_function = self._function("_simulation_run_terminal_copy")
        namespace: dict[str, object] = {}
        exec(
            compile(
                ast.Module(body=[terminal_function], type_ignores=[]),
                str(self.interface_path),
                "exec",
            ),
            namespace,
        )
        terminal_copy = namespace["_simulation_run_terminal_copy"]

        self.assertEqual(
            terminal_copy("success", None),
            ("Simulation complete", "The run finished successfully."),
        )
        self.assertEqual(
            terminal_copy("blocked", "internal blocker"),
            (
                "Simulation not started",
                "Complete the remaining setup items and try again.",
            ),
        )
        self.assertEqual(
            terminal_copy("error", "Provider API key missing"),
            ("Simulation stopped", "Review LLM Configuration and try again."),
        )
        self.assertEqual(
            terminal_copy("error", "locked execution plan changed"),
            (
                "Simulation stopped",
                "Review the locked simulation settings and try again.",
            ),
        )
        self.assertEqual(
            terminal_copy("error", "source artifact missing"),
            (
                "Simulation stopped",
                "Restore the required source data and try again.",
            ),
        )
        unknown = terminal_copy("error", "RAW_EXCEPTION_SENTINEL")
        self.assertNotIn("RAW_EXCEPTION_SENTINEL", " ".join(unknown))

    def test_successful_launch_freezes_plan_without_running_processor(self) -> None:
        captured: dict[str, object] = {}

        def start(runtime_root, repo_root, project_id, step_0_plan, *,
                  save_design_artifact, continuation_storage_root, watcher_enabled):
            self.assertEqual(save_design_artifact(), "test-design")
            self.assertEqual(continuation_storage_root, Path("/runtime"))
            self.assertFalse(watcher_enabled)
            captured.update(
                runtime_root=runtime_root,
                repo_root=repo_root,
                project_id=project_id,
                step_0_plan=step_0_plan,
            )
            return "simulation_attempt_test"

        streamlit_stub = _StreamlitStub()
        run_simulation = self._load_run_function(
            streamlit_stub=streamlit_stub,
            start_function=start,
        )
        attempt_id = run_simulation()

        self.assertEqual(attempt_id, "simulation_attempt_test")
        self.assertEqual(captured["project_id"], "project-test")
        self.assertEqual(
            streamlit_stub.session_state.simulation_last_run_status,
            "running",
        )
        self.assertIsNone(streamlit_stub.session_state.simulation_last_run_report)
        self.assertIs(
            streamlit_stub.session_state.simulation_last_step_0_plan,
            captured["step_0_plan"],
        )
        run_source = ast.get_source_segment(
            self.interface_source,
            self._function("_run_simulation_from_ui"),
        )
        self.assertNotIn("processor", run_source)
        self.assertNotIn(".run()", run_source)

    def test_failed_launch_and_blocked_run_retain_safe_feedback(self) -> None:
        def fail_start(*_args, **_kwargs):
            raise RuntimeError("SECRET_SENTINEL")

        failed_streamlit = _StreamlitStub()
        failed_run = self._load_run_function(
            streamlit_stub=failed_streamlit,
            start_function=fail_start,
        )
        failed_run()
        self.assertEqual(
            failed_streamlit.session_state.simulation_last_run_status,
            "error",
        )
        self.assertEqual(
            failed_streamlit.session_state.simulation_last_run_error,
            "Simulation could not start. No settings artifact or new run was created. Check the current run status.",
        )
        self.assertNotIn(
            "SECRET_SENTINEL",
            failed_streamlit.session_state.simulation_last_run_error,
        )
        self.assertIsNone(
            failed_streamlit.session_state.simulation_last_run_report
        )

        blocked_streamlit = _StreamlitStub()
        blocked_run = self._load_run_function(
            streamlit_stub=blocked_streamlit,
            start_function=fail_start,
            ready=False,
        )
        blocked_run()
        self.assertEqual(
            blocked_streamlit.session_state.simulation_last_run_status,
            "blocked",
        )


if __name__ == "__main__":
    unittest.main()
