from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from simulation_engine.runtime.reflection_ingestion_collector import (
    ReflectionIngestionCollector,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import (
    Agent,
    DockingProtocol,
    processor,
)
from simulation_engine.sub_agents.agent_memory import (
    AgentMemoryValidationError,
    EVENT_TYPES,
    MEMORY_EVENT_SCHEMA_VERSION,
    MEMORY_VIEW_SCHEMA_VERSION,
    Memory,
)


def _minimal_plan(*, elements: list[dict] | None = None) -> dict:
    return {
        "elements": list(elements or []),
        "abm": {},
        "network": {},
        "run_config": {
            "run_id": "outcome-removal-test",
            "decision_points": 1,
            "ticks_per_decision_point": 1,
            "reflection_ingestion": {"enabled": False},
        },
        "lifecycle": {"rules": []},
    }


class OutcomeRemovalTests(unittest.TestCase):
    def test_removed_identifiers_and_files_have_no_production_residue(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        removed_identifiers = (
            "environment_outcome",
            "outcome_injection",
            "authoritative_environment",
            "outcome_result",
            "feedback_locked",
            "CONTRACT_KIND_OUTCOME",
            "initialize_outcome_system",
            "_process_agent_outcome",
            "class outcome(",
        )
        residue: dict[str, list[str]] = {}
        for path in package_root.rglob("*"):
            if (
                not path.is_file()
                or path.suffix not in {".py", ".md"}
                or "tests" in path.parts
                or "__pycache__" in path.parts
            ):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            hits = [identifier for identifier in removed_identifiers if identifier in text]
            if hits:
                residue[str(path.relative_to(package_root))] = hits
        self.assertEqual(residue, {})

        removed_paths = (
            package_root / "docs" / "outcome_system_full_guide.md",
            package_root
            / "simulation_engine"
            / "element_contract_templates"
            / "base_outcome_contract_template.md",
            package_root
            / "simulation_engine"
            / "element_contract_templates"
            / "example_social_simulation_outcome_contract.md",
            package_root
            / "simulation_engine"
            / "element_contract_templates"
            / "outcome_contract_authoring_guide.md",
        )
        self.assertTrue(all(not path.exists() for path in removed_paths))

    def test_processor_rejects_legacy_step_zero_feedback(self) -> None:
        plan = _minimal_plan()
        plan["feedback"] = None
        with self.assertRaisesRegex(ValueError, "feedback.*no longer supported"):
            processor(plan, llm=lambda *_args, **_kwargs: "{}")

    def test_processor_rejects_reserved_removed_element_id(self) -> None:
        plan = _minimal_plan(
            elements=[
                {
                    "id": "outcome-system",
                    "type": "generator",
                    "contract": None,
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "belongs to a removed subsystem"):
            processor(plan, llm=lambda *_args, **_kwargs: "{}")

    def test_initialize_has_no_outcome_phase_or_result(self) -> None:
        phase_ids: list[str] = []

        class Dashboard:
            def on_phase_start(self, _processor, phase_id, _meta):
                phase_ids.append(phase_id)

        runtime = processor(
            _minimal_plan(),
            llm=lambda *_args, **_kwargs: "{}",
            dashboard=Dashboard(),
        )
        result = runtime.initialize()
        self.assertTrue(result["initialized"])
        self.assertNotIn("outcome_system", result)
        self.assertNotIn("initialize_outcome_system", phase_ids)

    def test_flat_agent_cycle_has_no_secondary_evaluation(self) -> None:
        calls: list[str] = []

        class StubAgent:
            id = "agent-1"
            element_type = "Agent"
            element_active = True
            llm = None

            def dock_and_send(self):
                calls.append("action")
                return {
                    "results": [],
                    "tools_allowed": 0,
                    "tools_rejected": 0,
                    "tools_total": 0,
                }

        runtime = processor(
            _minimal_plan(),
            llm=lambda *_args, **_kwargs: "{}",
        )
        runtime.elements = {"agent-1": StubAgent()}
        runtime._evaluate_active_agent_lifecycle_after_execution = (
            lambda **_kwargs: calls.append("lifecycle")
            or {"enabled": False}
        )
        runtime._run_conditional_execution_after_element = (
            lambda **_kwargs: calls.append("conditional")
            or {
                "enabled": False,
                "triggered": False,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }
        )
        report = runtime._step_element_cycle(
            {
                "step_id": "agent-cycle",
                "type": "element_cycle",
                "element_ids": ["agent-1"],
                "element_type": "Agent",
                "action": "dock_and_send",
            },
            dp=1,
            tick=1,
        )
        self.assertEqual(calls, ["action", "lifecycle", "conditional"])
        self.assertNotIn("outcome_result", str(report))
        self.assertIn("lifecycle_after_execution", report["element_results"]["agent-1"])

    def test_conditional_agent_cycle_preserves_action_lifecycle_branch_order(
        self,
    ) -> None:
        calls: list[str] = []

        class StubAgent:
            id = "agent-2"
            element_type = "Agent"
            element_active = True
            llm = None

            def dock_and_send(self):
                calls.append("action")
                return {
                    "results": [],
                    "tools_allowed": 0,
                    "tools_rejected": 0,
                    "tools_total": 0,
                }

        runtime = processor(
            _minimal_plan(),
            llm=lambda *_args, **_kwargs: "{}",
        )
        runtime.elements = {"agent-2": StubAgent()}
        runtime._evaluate_active_agent_lifecycle_after_execution = (
            lambda **_kwargs: calls.append("lifecycle")
            or {"enabled": False}
        )
        runtime._run_conditional_execution_after_element = (
            lambda **_kwargs: calls.append("conditional")
            or {
                "enabled": False,
                "triggered": False,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }
        )
        report = runtime._execute_conditional_element_request(
            request={
                "flow_id": "flow-1",
                "stage_index": 1,
                "parent_element_id": "agent-1",
                "element_id": "agent-2",
                "action": "dock_and_send",
            },
            dp=1,
            tick=1,
            step_id="agent-cycle",
            kwargs={},
            include_docking_results=True,
        )
        self.assertTrue(report["ok"])
        self.assertEqual(calls, ["action", "lifecycle", "conditional"])
        self.assertNotIn("outcome_result", str(report))

    def test_flat_agent_capture_token_brackets_exact_action_call(self) -> None:
        calls: list[str] = []

        class SpyCollector:
            enabled = True

            def begin_agent_execution(self, **_kwargs):
                calls.append("begin")
                return {"capture_token": "capture-1"}

            def record_agent_execution(self, **_kwargs):
                calls.append("record")
                return {"recorded": True, "accepted": False}

        class StubAgent:
            id = "agent-1"
            element_type = "Agent"
            element_active = True
            llm = None

            def dock_and_send(self):
                calls.append("action")
                return {
                    "results": [],
                    "tools_allowed": 0,
                    "tools_rejected": 0,
                    "tools_total": 0,
                }

        runtime = processor(_minimal_plan(), llm=lambda *_args, **_kwargs: "{}")
        runtime.reflection_collector = SpyCollector()
        runtime.elements = {"agent-1": StubAgent()}
        runtime._evaluate_active_agent_lifecycle_after_execution = (
            lambda **_kwargs: calls.append("lifecycle")
            or {"enabled": False}
        )
        runtime._run_conditional_execution_after_element = (
            lambda **_kwargs: calls.append("conditional")
            or {
                "enabled": False,
                "triggered": False,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }
        )
        runtime._step_element_cycle(
            {
                "step_id": "agent-cycle",
                "type": "element_cycle",
                "element_ids": ["agent-1"],
                "element_type": "Agent",
                "action": "dock_and_send",
            },
            dp=1,
            tick=1,
        )
        self.assertEqual(
            calls,
            ["begin", "action", "record", "lifecycle", "conditional"],
        )

    def test_conditional_agent_capture_token_brackets_exact_action_call(
        self,
    ) -> None:
        calls: list[str] = []

        class SpyCollector:
            enabled = True

            def begin_agent_execution(self, **_kwargs):
                calls.append("begin")
                return {"capture_token": "capture-conditional"}

            def record_agent_execution(self, **_kwargs):
                calls.append("record")
                return {"recorded": True, "accepted": False}

        class StubAgent:
            id = "agent-2"
            element_type = "Agent"
            element_active = True
            llm = None

            def dock_and_send(self):
                calls.append("action")
                return {
                    "results": [],
                    "tools_allowed": 0,
                    "tools_rejected": 0,
                    "tools_total": 0,
                }

        runtime = processor(_minimal_plan(), llm=lambda *_args, **_kwargs: "{}")
        runtime.reflection_collector = SpyCollector()
        runtime.elements = {"agent-2": StubAgent()}
        runtime._evaluate_active_agent_lifecycle_after_execution = (
            lambda **_kwargs: calls.append("lifecycle")
            or {"enabled": False}
        )
        runtime._run_conditional_execution_after_element = (
            lambda **_kwargs: calls.append("conditional")
            or {
                "enabled": False,
                "triggered": False,
                "tools_allowed": 0,
                "tools_rejected": 0,
            }
        )

        report = runtime._execute_conditional_element_request(
            request={
                "flow_id": "flow-1",
                "stage_index": 1,
                "parent_element_id": "agent-1",
                "element_id": "agent-2",
                "action": "dock_and_send",
            },
            dp=1,
            tick=1,
            step_id="agent-cycle",
            kwargs={},
            include_docking_results=True,
        )

        self.assertTrue(report["ok"])
        self.assertEqual(
            calls,
            ["begin", "action", "record", "lifecycle", "conditional"],
        )

    def test_result_redaction_never_adds_removed_fields(self) -> None:
        runtime = processor(
            _minimal_plan(),
            llm=lambda *_args, **_kwargs: "{}",
        )
        cases = [
            {
                "results": [{"allowed": True, "payload": {"content": ["ok"]}}],
                "tools_allowed": 1,
                "tools_rejected": 0,
            },
            {
                "results": [{"allowed": False, "reason": "unauthorized"}],
                "tools_allowed": 0,
                "tools_rejected": 1,
            },
            {
                "results": [],
                "tools_allowed": 0,
                "tools_rejected": 0,
            },
            {
                "results": [
                    {
                        "allowed": True,
                        "payload": {
                            "receiver_id": "ALL",
                            "content": ["broadcast"],
                        },
                    }
                ],
                "tools_allowed": 1,
                "tools_rejected": 0,
            },
        ]
        for result in cases:
            with self.subTest(result=result):
                report = runtime._conditional_redact_result(
                    result,
                    include_docking_results=True,
                    lifecycle_after_result={"enabled": False},
                    conditional_report={"triggered": False},
                )
                self.assertNotIn("outcome_result", str(report))

    def test_memory_v2_has_exactly_three_event_types(self) -> None:
        self.assertEqual(
            EVENT_TYPES,
            {"inbound_message", "self_decision", "outbound_delivery"},
        )
        self.assertEqual(MEMORY_EVENT_SCHEMA_VERSION, "simulation_memory_event.v2")
        self.assertEqual(MEMORY_VIEW_SCHEMA_VERSION, "simulation_memory_view.v2")

        memory = Memory(element_id="agent-1", profile={"role": "citizen"})
        with self.assertRaises(AgentMemoryValidationError):
            memory.append_event(
                event_type="environment_outcome",
                direction="inbound",
                source={"element_id": "legacy", "element_type": "Outcome"},
                targets=["agent-1"],
                content=["legacy"],
                status={"state": "landed"},
                authority="authoritative_environment",
            )

    def test_outcome_shaped_landing_is_an_ordinary_inbound_message(self) -> None:
        agent = Agent(
            id="agent-1",
            agent_type="citizen",
            profile={"role": "citizen"},
        )
        landed = agent.content_landing(
            DockingProtocol(
                sender_id="legacy-sender",
                receiver_id="agent-1",
                element_type="Outcome",
                content=[{"message": "ordinary payload"}],
                narrative="outcome_injection",
            )
        )
        event = landed["memory_event"]
        self.assertEqual(event["event_type"], "inbound_message")
        self.assertEqual(event["authority"], "reported")
        # The unregistered legacy sender keeps an unknown element type: the
        # payload's own element_type describes the tool, never the sender.
        self.assertEqual(event["source"]["element_type"], "unknown")
        self.assertNotIn("agent_type", event["source"])

    def test_reflection_collector_does_not_infer_answers_from_tool_rows(self) -> None:
        self.assertNotIn(
            "outcome_result",
            inspect.signature(
                ReflectionIngestionCollector.record_agent_execution
            ).parameters,
        )
        action_result = {
            "results": [
                {
                    "allowed": True,
                    "action_key": "direct_message",
                    "payload": {
                        "content": [{"message": "Normal agent story"}],
                        "narrative": "coordination",
                    },
                }
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ReflectionIngestionCollector(
                repo_root=Path(temp_dir),
                run_id="reflection-test",
                write_incremental=False,
            )
            begun = collector.begin_agent_execution(
                agent_id="agent-1",
                decision_point=1,
                tick=1,
                step_id="agent-cycle",
            )
            recorded = collector.record_agent_execution(
                execution_token=begun["capture_token"],
                agent_id="agent-1",
                action_result=action_result,
                decision_point=1,
                tick=1,
                step_id="agent-cycle",
            )
            self.assertTrue(recorded["recorded"])
            self.assertFalse(recorded["accepted"])
            summary = collector.finalize(status="success")
            self.assertEqual(summary["missing_envelope_count"], 1)
            self.assertEqual(summary["decision_context_count"], 0)
            self.assertFalse(summary["saved_canonical"])

    def test_stale_v1_reflection_config_key_is_rejected(self) -> None:
        plan = _minimal_plan()
        plan["run_config"]["reflection_ingestion"]["skip_empty"] = True
        with self.assertRaisesRegex(ValueError, "unsupported keys: skip_empty"):
            processor(plan, llm=lambda *_args, **_kwargs: "{}")


if __name__ == "__main__":
    unittest.main()
