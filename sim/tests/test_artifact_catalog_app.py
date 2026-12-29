from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.fragment_app_test import FragmentAppTest as AppTest

from simulation_artifacts import ArtifactRepository
from simulation_engine.headless.models import SimulationRunState, SimulationRunView
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV
from tests.llm_lock_steps import lock_llm_configuration
from tests.test_pre_simulation_project_reader import _make_project


ARTIFACT_RUNTIME_ROOT_ENV = "SIMULATION_ARTIFACT_RUNTIME_ROOT"


class ArtifactCatalogAppTests(unittest.TestCase):
    @staticmethod
    def _app_path() -> Path:
        return (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )

    @staticmethod
    def _button(app: AppTest, label: str):
        return next(button for button in app.button if button.label == label)

    def _fresh_app(self, temp_root: Path) -> tuple[AppTest, ArtifactRepository]:
        runtime_root = temp_root / "runtime_data"
        environment = {
            PROJECT_ROOT_ENV: str(temp_root / "projects"),
            ARTIFACT_RUNTIME_ROOT_ENV: str(runtime_root),
            "MPLCONFIGDIR": str(temp_root / "matplotlib"),
        }
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        # AppTest does not retain v2 component registrations across runners.
        # Keep run polling real while replacing only the response-log renderer.
        response_log = patch("simulation_engine.interface_designs.response_preview_panel.render_response_log")
        response_log.start()
        self.addCleanup(response_log.stop)
        app = AppTest.from_file(
            str(self._app_path()),
            default_timeout=30,
        )
        # The catalogue controls are persistent on the original layout.
        app.session_state["_simulation_dashboard_layout_override"] = "Original"
        app.run(timeout=30)
        return app, ArtifactRepository(runtime_root)

    @staticmethod
    def _install_locked_llm_state(app: AppTest) -> dict:
        descriptor = {
            "provider": "ollama",
            "model": "hermes-4:405b",
            "timeout": 120,
            "request_kwargs": {
                "temperature": 0.2,
                "max_tokens": 512,
                "top_p": 0.9,
                "seed": 42,
                "reasoning_effort": "off",
            },
            "concurrent_requests": 1,
            "api_key_status": "available",
        }
        namespaces = {
            "generator_planner": "sim_engine_generator_planner",
            "generator_responder": "sim_engine_generator_responder",
            "generator_tool": "sim_engine_generator_tool",
            "task_planner": "sim_engine_agent_task_planner",
            "decomposition": "sim_engine_agent_decomposition",
            "responder": "sim_engine_agent_responder",
            "summary": "sim_engine_agent_summary",
            "tool_planner": "sim_engine_agent_tool_planner",
            "tool_execution": "sim_engine_agent_tool_execution",
        }
        for namespace in namespaces.values():
            app.session_state[f"provider_locked_{namespace}"] = True
            app.session_state[f"locked_provider_{namespace}"] = "ollama"
            app.session_state[f"llm_locked_{namespace}"] = True
            app.session_state[f"llm_payload_descriptor_{namespace}"] = deepcopy(
                descriptor
            )
            app.session_state[f"llm_config_locked_{namespace}"] = deepcopy(
                descriptor
            )
            app.session_state[f"llm_concurrent_requests_{namespace}"] = 1
            app.session_state[f"provider_selectbox_{namespace}"] = "Ollama"
            app.session_state[f"model_selectbox_{namespace}"] = descriptor["model"]
            app.session_state[f"timeout_{namespace}"] = descriptor["timeout"]
            for name, value in descriptor["request_kwargs"].items():
                if name == "reasoning_effort":
                    key = f"reasoning_ollama_hermes_4_405b_{namespace}"
                else:
                    key = f"param_ollama_{name}_{namespace}"
                app.session_state[key] = value
        bundle = {
            "schema_version": "simulation_engine_llm_configuration.v2",
            "generator": {
                "planner": deepcopy(descriptor),
                "responder": deepcopy(descriptor),
                "tool": deepcopy(descriptor),
            },
            "agent": {
                role: deepcopy(descriptor)
                for role in (
                    "task_planner",
                    "decomposition",
                    "responder",
                    "summary",
                    "tool_planner",
                    "tool_execution",
                )
            },
            "all_locked": True,
        }
        app.session_state["sim_engine_llm_configuration"] = deepcopy(bundle)
        app.session_state["llm_locked"] = True
        app.session_state["provider_locked"] = True
        return bundle

    @staticmethod
    def _make_ready_agent_project(temp_root: Path) -> None:
        _make_project(
            temp_root / "projects",
            1,
            standalone_nodes=[
                {
                    "element_id": "agent-1",
                    "element_type": "agent",
                    "agent_type": "fixture",
                    "label": "Fixture Agent",
                    "profile": {"age": 30},
                    "pathways": [],
                    "agent_prompt_design": {
                        "schema_version": "simulation_agent_prompt_design.v3",
                        "task_planner_instructions": "Plan the authored task.",
                        "responder_instructions": "Answer using the evidence.",
                        "authored_task": "Assess the current state.",
                        "authored_items": [
                            {
                                "item_id": "A1",
                                "kind": "question",
                                "text": "What is the current state?",
                                "authored_subitem_ordinal": 1,
                                "outcome_contract": {
                                    "mode": "open_response",
                                    "options": [
                                        {
                                            "key": "OPEN_RESPONSE",
                                            "label": "Open response",
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                }
            ],
            publication_agent_count=1,
        )

    def test_empty_catalog_refresh_and_invalid_file_reporting(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            app, _repository = self._fresh_app(temp_root)

            self.assertEqual(list(app.exception), [])
            selector = app.selectbox(key="artifact_catalog_selector")
            self.assertTrue(selector.disabled)
            self.assertTrue(
                any(
                    "No saved artifacts in this project" in str(message.value)
                    for message in app.caption
                )
            )
            self.assertTrue(app.button(key="load_saved_artifact_btn").disabled)

            artifact_dir = temp_root / "runtime_data" / "run_old" / "artifacts"
            artifact_dir.mkdir(parents=True)
            (artifact_dir / "prototype.json").write_text(
                json.dumps(
                    {
                        "meta": {
                            "kind": "simulation_design_artifact",
                            "schema_version": 9,
                        }
                    }
                ),
                encoding="utf-8",
            )
            app.run(timeout=30)

            self.assertEqual(list(app.exception), [])
            self.assertTrue(app.selectbox(key="artifact_catalog_selector").disabled)
            captions = [str(message.value) for message in app.caption]
            self.assertFalse(any("artifact is unavailable" in text for text in captions))

    def test_save_dropdown_explicit_load_and_no_rerun_loop(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            app, repository = self._fresh_app(temp_root)
            self._button(app, "Add Layer").click().run(timeout=30)

            app.session_state["simulation_type"] = "Crime"

            app.button(key="save_artifact_btn").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])
            project_id = app.session_state["active_simulation_project_id"]
            catalog = repository.discover(project_id)
            self.assertEqual(len(catalog.records), 1)
            record = catalog.records[0]
            source_run_id = record.source_run_id
            self.assertEqual(record.status, "draft")
            self.assertEqual(app.session_state["active_run_id"], source_run_id)
            self.assertIn("runtime_data", str(app.session_state["last_saved_artifact_path"]))

            payload_text = record.path.read_text(encoding="utf-8").casefold()
            for forbidden in ("api_key\"", "apikey\"", "password\"", "secret\""):
                self.assertNotIn(forbidden, payload_text)

            app.run(timeout=30)
            selector = app.selectbox(key="artifact_catalog_selector")
            self.assertFalse(selector.disabled)
            self.assertEqual(len(selector.options), 1)
            self.assertIn("Draft", selector.options[0])
            self.assertIn(source_run_id, selector.options[0])
            self.assertTrue(app.button(key="load_saved_artifact_btn").disabled)

            self._button(app, "Add Layer").click().run(timeout=30)
            self.assertEqual(len(app.session_state["layer_"]), 2)
            app.session_state["artifact_catalog_selector"] = record.artifact_id
            app.run(timeout=30)
            self.assertFalse(app.button(key="load_saved_artifact_btn").disabled)
            app.button(key="load_saved_artifact_btn").click().run(timeout=30)

            self.assertEqual(list(app.exception), [])
            self.assertEqual(len(app.session_state["layer_"]), 1)
            self.assertEqual(
                app.session_state["last_loaded_artifact_id"],
                record.artifact_id,
            )
            self.assertEqual(
                app.session_state["restored_artifact_source_run_id"],
                source_run_id,
            )
            self.assertEqual(app.session_state["simulation_type"], "Crime")
            restored_run_id = str(app.session_state["active_run_id"])
            self.assertNotEqual(restored_run_id, source_run_id)

            app.run(timeout=30)
            app.run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["active_run_id"], restored_run_id)
            self.assertEqual(
                app.session_state["last_loaded_artifact_id"],
                record.artifact_id,
            )

    def test_duplicate_artifact_name_renders_safe_error_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            project_id = app.session_state["active_simulation_project_id"]
            self._button(app, "Add Layer").click().run(timeout=30)
            name_input = app.text_input(
                key=f"simulation_artifact_name_{project_id}"
            )
            name_input.set_value("Baseline").run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)

            app.text_input(
                key=f"simulation_artifact_name_{project_id}"
            ).set_value("Baseline").run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)

            self.assertEqual(list(app.exception), [])
            self.assertEqual(len(repository.discover(project_id).records), 1)
            feedback = "\n".join(str(message.value) for message in app.error)
            self.assertIn("Artifact could not be saved", feedback)
            self.assertIn("different unique name", feedback)
            self.assertNotIn("ArtifactConflictError", feedback)

    def test_corrupt_project_catalog_renders_stable_unavailable_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            app, repository = self._fresh_app(temp_root)
            repository.catalog_path.write_text("{broken", encoding="utf-8")

            app.run(timeout=30)

            self.assertEqual(list(app.exception), [])
            feedback = "\n".join(str(message.value) for message in app.error)
            self.assertIn("Simulation projects are unavailable", feedback)
            self.assertNotIn(str(repository.catalog_path), feedback)

    def test_project_switch_clears_workspace_and_loads_each_projects_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            first_project_id = app.session_state["active_simulation_project_id"]
            self._button(app, "Add Layer").click().run(timeout=30)
            app.text_input(
                key=f"simulation_artifact_name_{first_project_id}"
            ).set_value("First project artifact").run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)
            first_record = repository.discover(first_project_id).records[0]
            app.session_state["simulation_last_run_report"] = {"old": True}
            app.session_state["simulation_headless_report_cache_key"] = "old"
            app.session_state["api_key_test_provider"] = "test-credential"

            second = repository.create_project("Second Project")
            app.run(timeout=30)
            app.selectbox(key="simulation_project_selector").select(
                second.project_id
            ).run(timeout=30)

            self.assertEqual(
                app.session_state["active_simulation_project_id"],
                second.project_id,
            )
            self.assertEqual(list(app.exception), [])
            self.assertIsNone(app.session_state["active_run_id"])
            self.assertEqual(app.session_state["layer_"], [])
            self.assertIsNone(app.session_state["simulation_last_run_report"])
            self.assertIsNone(app.session_state["simulation_headless_report_cache_key"])
            self.assertEqual(app.session_state["api_key_test_provider"], "test-credential")
            self.assertFalse(app.session_state["is_network_locked"])
            self.assertTrue(app.selectbox(key="artifact_catalog_selector").disabled)
            self.assertEqual(
                len(repository.discover(first_project_id).records),
                1,
            )
            self.assertEqual(repository.discover(second.project_id).records, ())

            self._button(app, "Add Layer").click().run(timeout=30)
            self._button(app, "Add Layer").click().run(timeout=30)
            app.text_input(
                key=f"simulation_artifact_name_{second.project_id}"
            ).set_value("Second project artifact").run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)
            self.assertEqual(
                [record.name for record in repository.discover(second.project_id).records],
                ["Second project artifact"],
            )
            second_record = repository.discover(second.project_id).records[0]
            for project_id, record, layer_count in (
                (first_project_id, first_record, 1),
                (second.project_id, second_record, 2),
                (first_project_id, first_record, 1),
            ):
                app.selectbox(key="simulation_project_selector").select(project_id).run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(app.session_state["layer_"], [])
                picker = app.selectbox(key="artifact_catalog_selector")
                self.assertFalse(picker.disabled)
                self.assertIsNone(picker.value)
                picker.select(record.artifact_id).run(timeout=30)
                self.assertFalse(app.button(key="load_saved_artifact_btn").disabled)
                app.button(key="load_saved_artifact_btn").click().run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(len(app.session_state["layer_"]), layer_count)
                self.assertEqual(app.session_state["last_loaded_artifact_id"], record.artifact_id)
                self.assertEqual(app.session_state["active_simulation_project_id"], project_id)
                self.assertEqual(len(app.session_state["flow_state"].nodes), 0)
                self.assertEqual(len(repository.discover(project_id).records), 1)

    @staticmethod
    def _run_view(project_id: str, status: str) -> SimulationRunView:
        return SimulationRunView(state=SimulationRunState(
            attempt_id="test_attempt", project_id=project_id, run_id="test_run",
            worker_instance_id="test_worker", input_fingerprint="test_fingerprint",
            revision=1, status=status, phase=status, committed_sequence=0,
            created_at="2026-10-19T00:00:00+00:00", updated_at="2026-10-19T00:00:00+00:00",
        ))

    def test_project_switch_disabled_for_active_runs_and_enabled_for_terminal_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, _ = self._fresh_app(Path(temp_dir))
            project_id = app.session_state["active_simulation_project_id"]
            for status in ("queued", "starting", "running", "cancelling", "completed", "failed", "cancelled"):
                with self.subTest(status=status), patch(
                    "simulation_engine.headless.read_active_simulation_attempt_id", return_value="test_attempt",
                ), patch("simulation_engine.headless.read_simulation_run_view",
                         return_value=self._run_view(project_id, status)):
                    app.run(timeout=30)
                    self.assertEqual(list(app.exception), [])
                    blocked = status in {"queued", "starting", "running", "cancelling"}
                    self.assertEqual(app.selectbox(key="simulation_project_selector").disabled, blocked)
                    self.assertEqual(self._button(app, "+ New project").disabled, blocked)

    def test_project_switch_rechecks_run_started_after_selector_rendered(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            first_id = app.session_state["active_simulation_project_id"]
            self._button(app, "Add Layer").click().run(timeout=30)
            second = repository.create_project("Second")
            app.run(timeout=30)
            with patch("simulation_engine.headless.read_active_simulation_attempt_id",
                       return_value="test_attempt"), patch(
                "simulation_engine.headless.read_simulation_run_view",
                return_value=self._run_view(first_id, "running"),
            ):
                app.selectbox(key="simulation_project_selector").select(second.project_id).run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["active_simulation_project_id"], first_id)
            self.assertEqual(app.selectbox(key="simulation_project_selector").value, first_id)
            self.assertEqual(len(app.session_state["layer_"]), 1)
            self.assertTrue(app.selectbox(key="simulation_project_selector").disabled)

    def test_corrupt_run_status_blocks_switching_until_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            project_id = app.session_state["active_simulation_project_id"]
            pointer = repository.runtime_root / "simulation_headless" / project_id / "runtime" / "active_run.json"
            pointer.parent.mkdir(parents=True)
            pointer.write_text("{broken", encoding="utf-8")
            app.run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertTrue(app.selectbox(key="simulation_project_selector").disabled)
            pointer.unlink()
            app.button(key="retry_project_simulation_status").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertFalse(app.selectbox(key="simulation_project_selector").disabled)

    def test_deferred_load_rejects_wrong_project_and_active_run(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            self._button(app, "Add Layer").click().run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)
            first_id = app.session_state["active_simulation_project_id"]
            record = repository.discover(first_id).records[0]
            loaded = repository.load(record.artifact_id)
            second = repository.create_project("Second")
            app.run(timeout=30)
            app.selectbox(key="simulation_project_selector").select(second.project_id).run(timeout=30)
            for origin in (first_id, second.project_id):
                app.session_state["pending_simulation_artifact_load"] = {
                    "project_id": origin, "artifact": loaded,
                }
                app.run(timeout=30)
                self.assertEqual(list(app.exception), [])
                self.assertEqual(app.session_state["layer_"], [])
                self.assertIsNone(app.session_state["last_loaded_artifact_id"])
                self.assertTrue(list(app.error))
            app.selectbox(key="simulation_project_selector").select(first_id).run(timeout=30)
            app.session_state["pending_simulation_artifact_load"] = {
                "project_id": first_id, "artifact": loaded,
            }
            with patch("simulation_engine.headless.read_active_simulation_attempt_id",
                       return_value="test_attempt"), patch(
                "simulation_engine.headless.read_simulation_run_view",
                return_value=self._run_view(first_id, "running"),
            ):
                app.run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["layer_"], [])
            self.assertTrue(list(app.error))

    def test_project_crud_controls_open_validated_dialogs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, _repository = self._fresh_app(Path(temp_dir))
            project_id = app.session_state["active_simulation_project_id"]

            self._button(app, "+ New project").click().run(timeout=30)
            self.assertEqual(
                next(
                    item for item in app.text_input if item.label == "Project name"
                ).value,
                "",
            )
            self.assertTrue(
                any(button.label == "Create project" for button in app.button)
            )

            app.run(timeout=30)
            self._button(app, "Rename project").click().run(timeout=30)
            self.assertEqual(
                app.text_input(
                    key=f"rename_simulation_project_name_{project_id}"
                ).value,
                "Untitled Project",
            )

            app.run(timeout=30)
            self._button(app, "Delete project").click().run(timeout=30)
            self.assertEqual(
                app.text_input(
                    key=f"delete_simulation_project_confirmation_{project_id}"
                ).value,
                "",
            )
            self.assertTrue(
                app.button(
                    key=f"confirm_delete_simulation_project_{project_id}"
                ).disabled
            )

    def test_create_and_delete_project_use_empty_workspace_transition(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            first_id = app.session_state["active_simulation_project_id"]
            self._button(app, "Add Layer").click().run(timeout=30)
            self._button(app, "+ New project").click().run(timeout=30)
            next(item for item in app.text_input if item.label == "Project name").set_value("Created project")
            self._button(app, "Create project").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])
            created_id = app.session_state["active_simulation_project_id"]
            self.assertNotEqual(created_id, first_id)
            self.assertEqual(app.session_state["layer_"], [])
            self._button(app, "Add Layer").click().run(timeout=30)
            self._button(app, "Delete project").click().run(timeout=30)
            app.text_input(key=f"delete_simulation_project_confirmation_{created_id}").set_value("Created project").run(timeout=30)
            app.button(key=f"confirm_delete_simulation_project_{created_id}").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["active_simulation_project_id"], first_id)
            self.assertEqual(app.session_state["layer_"], [])
            self.assertEqual([p.project_id for p in repository.list_projects()], [first_id])

    def test_switch_into_project_with_active_run_reconnects_and_locks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            second = repository.create_project("Running project")
            self._button(app, "Add Layer").click().run(timeout=30)
            with patch("simulation_engine.headless.read_active_simulation_attempt_id",
                       side_effect=lambda root, project_id: "test_attempt" if project_id == second.project_id else None), patch(
                "simulation_engine.headless.read_simulation_run_view",
                return_value=self._run_view(second.project_id, "running"),
            ), patch(
                "simulation_engine.headless.monitoring.read_attempt_metadata",
                return_value=(self._run_view(second.project_id, "running").state, {}),
            ):
                app.selectbox(key="simulation_project_selector").select(second.project_id).run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["active_simulation_project_id"], second.project_id)
            self.assertEqual(app.session_state["layer_"], [])
            self.assertEqual(app.session_state["simulation_headless_attempt_id"], "test_attempt")
            self.assertTrue(app.selectbox(key="simulation_project_selector").disabled)
            self.assertTrue(any(button.label == "Cancel Simulation" for button in app.button))

    def test_project_switch_cancels_stale_load_and_missing_destination_preserves_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            first_id = app.session_state["active_simulation_project_id"]
            self._button(app, "Add Layer").click().run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)
            loaded = repository.load(repository.discover(first_id).records[0].artifact_id)
            second = repository.create_project("Second")
            app.run(timeout=30)
            app.session_state["pending_simulation_artifact_load"] = {
                "project_id": first_id, "artifact": loaded,
            }
            app.selectbox(key="simulation_project_selector").select(second.project_id).run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["layer_"], [])
            self.assertFalse(list(app.error))
            self.assertNotIn("pending_simulation_artifact_load", app.session_state.filtered_state)
            self._button(app, "Add Layer").click().run(timeout=30)
            repository.delete_project(first_id)
            app.selectbox(key="simulation_project_selector").select(first_id).run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(app.session_state["active_simulation_project_id"], second.project_id)
            self.assertEqual(len(app.session_state["layer_"]), 1)

    def test_artifact_actions_open_rename_and_delete_dialogs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            project_id = app.session_state["active_simulation_project_id"]
            self._button(app, "Add Layer").click().run(timeout=30)
            app.text_input(
                key=f"simulation_artifact_name_{project_id}"
            ).set_value("Original name").run(timeout=30)
            app.button(key="save_artifact_btn").click().run(timeout=30)
            record = repository.discover(project_id).records[0]

            app.session_state["artifact_catalog_selector"] = record.artifact_id
            app.run(timeout=30)
            app.button(key="rename_saved_artifact_btn").click().run(timeout=30)
            rename_input = app.text_input(
                key=f"rename_artifact_name_{record.artifact_id}"
            )
            self.assertEqual(rename_input.value, "Original name")
            self.assertTrue(
                any(
                    button.label == "Save" and button.key != "save_artifact_btn"
                    for button in app.button
                )
            )

            app.session_state["artifact_catalog_selector"] = record.artifact_id
            app.run(timeout=30)
            app.button(key="delete_saved_artifact_btn").click().run(timeout=30)
            self.assertFalse(
                app.button(key=f"confirm_delete_artifact_{record.artifact_id}").disabled
            )
            self.assertTrue(record.path.exists())

    def test_spread_settings_restore_into_widgets_without_runtime_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            self._button(app, "Add Layer").click().run(timeout=30)
            self._button(app, "Lock").click().run(timeout=30)
            self.assertTrue(app.session_state["is_network_locked"])
            lock_llm_configuration(app)

            app.selectbox(key="abm_authoring_mode_label").set_value(
                "Use spread module: Spread Module"
            ).run(timeout=30)
            self._button(app, "Lock grid size").click().run(timeout=30)
            app.button(key="abm_spawn_lock_btn").click().run(timeout=30)
            self.assertTrue(app.session_state["abm_spawn_design_locked"])

            app.slider(
                key="spread_abm_param_spread_module_steps"
            ).set_value(37).run(timeout=30)
            app.selectbox(
                key="spread_abm_param_spread_module_bias_direction"
            ).set_value("W").run(timeout=30)
            app.slider(
                key="spread_abm_param_spread_module_bias_strength"
            ).set_value(1.25).run(timeout=30)
            expected_params = dict(app.session_state["spread_abm_module_params"])
            expected_delays = dict(
                app.session_state["spread_abm_transition_delays"]
            )
            expected_probabilities = dict(
                app.session_state["spread_abm_transition_probabilities"]
            )
            expected_thresholds = dict(
                app.session_state["spread_abm_transition_thresholds"]
            )

            app.session_state["spread_abm_result"] = object()
            app.button(key="save_artifact_btn").click().run(timeout=30)
            project_id = app.session_state["active_simulation_project_id"]
            record = repository.discover(project_id).records[0]

            app.slider(
                key="spread_abm_param_spread_module_steps"
            ).set_value(9).run(timeout=30)
            app.selectbox(
                key="spread_abm_param_spread_module_bias_direction"
            ).set_value("N").run(timeout=30)
            app.slider(
                key="spread_abm_param_spread_module_bias_strength"
            ).set_value(0.1).run(timeout=30)

            app.session_state["artifact_catalog_selector"] = record.artifact_id
            app.run(timeout=30)
            app.button(key="load_saved_artifact_btn").click().run(timeout=30)

            self.assertEqual(list(app.exception), [])
            self.assertNotIn("spread_abm_result", app.session_state)
            self.assertEqual(
                app.session_state["spread_abm_module_params"],
                expected_params,
            )
            self.assertEqual(
                app.session_state["spread_abm_transition_delays"],
                expected_delays,
            )
            self.assertEqual(
                app.session_state["spread_abm_transition_probabilities"],
                expected_probabilities,
            )
            self.assertEqual(
                app.session_state["spread_abm_transition_thresholds"],
                expected_thresholds,
            )
            self.assertEqual(
                app.slider(
                    key="spread_abm_param_spread_module_steps"
                ).value,
                37,
            )
            self.assertEqual(
                app.selectbox(
                    key="spread_abm_param_spread_module_bias_direction"
                ).value,
                "W",
            )
            self.assertAlmostEqual(
                app.slider(
                    key="spread_abm_param_spread_module_bias_strength"
                ).value,
                1.25,
            )

    def test_ready_manual_and_automatic_round_trip_preserves_step_zero_design(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            self._make_ready_agent_project(temp_root)
            app, repository = self._fresh_app(temp_root)
            app.selectbox(key="project_network_selector").select("1").run(
                timeout=30
            )
            app.button(key="load_project_network_btn").click().run(timeout=30)
            self._button(app, "Lock").click().run(timeout=30)
            lock_llm_configuration(app)
            self._button(app, "Lock grid size").click().run(timeout=30)
            next(
                button
                for button in app.button
                if str(button.key).startswith("abm_spawn_save_layer_")
            ).click().run(timeout=30)
            app.button(key="abm_spawn_lock_btn").click().run(timeout=30)
            self.assertTrue(app.session_state["abm_spawn_design_locked"])
            save_dp = next(
                button
                for button in app.button
                if str(button.key).startswith("save_button_")
            )
            save_dp.click().run(timeout=30)
            app.button(key="lock_abm_design_btn").click().run(timeout=30)
            self.assertTrue(app.session_state["abm_design_locked"])

            app.button(key="lock_lifecycle_configuration_btn").click().run(
                timeout=30
            )
            self.assertTrue(app.session_state["lifecycle_locked"])
            app.button(key="lock_exposure_design_btn").click().run(timeout=30)
            self.assertTrue(app.session_state["exposure_locked"])

            expected_llm = self._install_locked_llm_state(app)
            app.run(timeout=30)
            self.assertTrue(
                app.session_state["sim_engine_llm_configuration"]["all_locked"]
            )
            app.session_state["sim_loop_locked"] = True
            app.session_state["sim_loop_ordered_tags"] = []
            app.session_state["locked_execution_plan"] = []
            app.session_state["conditional_execution_rows"] = []
            app.session_state["locked_conditional_execution"] = {"flows": []}
            app.session_state["locked_decision_point_hooks"] = {}
            app.run(timeout=30)

            with patch(
                "simulation_engine.headless.api._create_attempt",
                return_value="simulation_attempt_test_before",
            ) as create_attempt:
                self._button(app, "Run Simulation").click().run(timeout=30)
            before_plan = deepcopy(
                app.session_state["simulation_last_step_0_plan"]
            )
            self.assertIsInstance(before_plan, dict)
            project_id = app.session_state["active_simulation_project_id"]
            automatic = repository.discover(project_id).records
            self.assertEqual(len(automatic), 1)
            record = automatic[0]
            self.assertEqual(record.status, "ready")
            self.assertTrue(record.name.startswith("Run settings · "))
            self.assertEqual(record.source_run_id, before_plan["run_config"]["run_id"])
            self.assertEqual(create_attempt.call_args.kwargs["design_artifact_id"], record.artifact_id)
            self.assertEqual(app.session_state["last_saved_artifact_path"], str(record.path.resolve()))
            app.run(timeout=30)
            self.assertEqual(len(repository.discover(project_id).records), 1)

            app.button(key="save_artifact_btn").click().run(timeout=30)
            records = repository.discover(project_id).records
            self.assertEqual(len(records), 2)
            manual = next(item for item in records if item.artifact_id != record.artifact_id)
            self.assertEqual(repository.load(manual.artifact_id).snapshot.sections(),
                             repository.load(record.artifact_id).snapshot.sections())

            # Restore through a genuinely fresh Streamlit session. A Ready
            # automatically saved artifact must rebuild its signaling metadata,
            # not from Agent/import state left behind by the saving session.
            app, _repository = self._fresh_app(temp_root)
            self.assertEqual(dict(app.session_state["agent_descriptors"]), {})
            self.assertEqual(dict(app.session_state["generator_descriptors"]), {})
            self.assertEqual(dict(app.session_state["element_import_context"]), {})
            app.session_state["artifact_catalog_selector"] = record.artifact_id
            app.run(timeout=30)
            app.button(key="load_saved_artifact_btn").click().run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(list(app.error), [])
            self.assertTrue(app.session_state["is_network_locked"])
            self.assertTrue(app.session_state["grid_lock"])
            self.assertTrue(app.session_state["abm_spawn_design_locked"])
            self.assertTrue(app.session_state["abm_design_locked"])
            self.assertTrue(app.session_state["lifecycle_locked"])
            self.assertTrue(app.session_state["exposure_locked"])
            self.assertTrue(app.session_state["sim_loop_locked"])
            self.assertEqual(
                app.session_state["sim_engine_llm_configuration"],
                expected_llm,
            )

            with patch(
                "simulation_engine.headless.api._create_attempt",
                return_value="simulation_attempt_test_after",
            ) as create_attempt:
                self._button(app, "Run Simulation").click().run(timeout=30)
            self.assertEqual(len(repository.discover(project_id).records), 3)
            new_id = create_attempt.call_args.kwargs["design_artifact_id"]
            self.assertNotEqual(new_id, record.artifact_id)
            after_plan = deepcopy(app.session_state["simulation_last_step_0_plan"])
            before_plan["run_config"].pop("run_id", None)
            after_plan["run_config"].pop("run_id", None)
            self.assertEqual(set(after_plan), set(before_plan))
            for section_name in before_plan:
                self.assertEqual(
                    after_plan[section_name],
                    before_plan[section_name],
                    section_name,
                )


    def test_pending_artifact_restore_failure_renders_one_shot_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, _repository = self._fresh_app(Path(temp_dir))

            app.session_state["pending_simulation_artifact_load"] = object()
            app.run(timeout=30)

            self.assertEqual(list(app.exception), [])
            feedback = "\n".join(str(message.value) for message in app.error)
            self.assertIn("Artifact could not be restored", feedback)
            self.assertIn("left unchanged", feedback)
            session_keys = set(app.session_state.filtered_state)
            self.assertNotIn("pending_simulation_artifact_load", session_keys)
            self.assertNotIn("artifact_restore_failure", session_keys)

            app.run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(len(list(app.error)), 0)

    def test_artifact_load_is_deferred_and_consumed_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app, repository = self._fresh_app(Path(temp_dir))
            self._button(app, "Add Layer").click().run(timeout=30)
            app.session_state["simulation_type"] = "Crime"
            app.button(key="save_artifact_btn").click().run(timeout=30)
            project_id = app.session_state["active_simulation_project_id"]
            record = repository.discover(project_id).records[0]

            self._button(app, "Add Layer").click().run(timeout=30)
            self.assertEqual(len(app.session_state["layer_"]), 2)
            app.session_state["artifact_catalog_selector"] = record.artifact_id
            app.run(timeout=30)
            app.button(key="load_saved_artifact_btn").click().run(timeout=30)

            self.assertEqual(list(app.exception), [])
            self.assertEqual(len(app.session_state["layer_"]), 1)
            self.assertEqual(
                app.session_state["last_loaded_artifact_id"],
                record.artifact_id,
            )
            self.assertNotIn(
                "pending_simulation_artifact_load",
                set(app.session_state.filtered_state),
            )
            self.assertEqual(
                "\n".join(str(message.value) for message in app.error),
                "",
            )

            app.run(timeout=30)
            self.assertEqual(list(app.exception), [])
            self.assertEqual(
                app.session_state["last_loaded_artifact_id"],
                record.artifact_id,
            )


if __name__ == "__main__":
    unittest.main()
