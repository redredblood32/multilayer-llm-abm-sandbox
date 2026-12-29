from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
from simulation_engine.sub_agents.generator_main import (
    GENERATOR_CONTEXT_SCHEMA_VERSION,
    Generator,
    GeneratorValidationError,
    normalize_generator_abm_access,
)


def _generator(*args, **kwargs) -> Generator:
    """Standalone activation fixture with a processor-equivalent clock."""
    generator = Generator(*args, **kwargs)
    generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}
    return generator


def _network(*receiver_ids: str) -> dict:
    return {
        "connected_elements": [
            {"id": receiver_id, "attributes": {"narrative": ""}}
            for receiver_id in receiver_ids
        ]
    }


class _Receiver:
    element_active = True

    def __init__(self, receiver_id: str, events: list[str]):
        self.receiver_id = receiver_id
        self.events = events
        self.landed = []

    def content_landing(self, payload):
        self.events.append(f"dock:{self.receiver_id}")
        self.landed.append(payload)
        return {"landed": True}


def _decision_activation_context(prompt: str) -> dict:
    """Extract the frozen activation context from one decision-stage prompt."""
    context_json = prompt.split("CURRENT ACTIVATION CONTEXT", 1)[1]
    context_json = context_json.split("When outbound work is required", 1)[0]
    return json.loads(context_json)["activation_context"]


class GeneratorMainTests(unittest.TestCase):
    def test_runtime_reexports_canonical_generator(self):
        self.assertIs(runtime.Generator, Generator)

    def test_profile_free_contract_and_activation_context(self):
        contract = (
            "# Prompt\n"
            "## Behaviour and Domain Context\n"
            "Prioritise public safety.\n\n"
            "## Role and Operational Scope\n"
            "Coordinate hazard notifications.\n\n"
            "# Task\n"
            "## Tool Planning Policy\n"
            "Notify relevant responders."
        )

        generator = _generator("generator-1", contract=contract)
        parsed = generator.read_contract()
        context = generator.build_task_from_json_task()

        self.assertEqual(set(parsed), {"prompt", "task"})
        self.assertNotIn("profile", generator.json_task)
        self.assertFalse(hasattr(generator, "profile"))
        self.assertNotIn("profile", context)
        self.assertEqual(context["authored_prompt"], parsed["prompt"])
        self.assertEqual(context["task"], parsed["task"])

    def test_legacy_profile_is_folded_into_generator_prompt(self):
        generator = _generator(
            "generator-1",
            contract={
                "prompt": "## Role\nCoordinate hazards.",
                "profile": "Be concise and risk-aware.",
                "task": "Warn relevant responders.",
            },
        )

        parsed = generator.read_contract()

        self.assertEqual(set(parsed), {"prompt", "task"})
        self.assertTrue(
            parsed["prompt"].startswith(
                "## Behaviour and Domain Context\n"
                "Be concise and risk-aware."
            )
        )
        self.assertIn("## Role\nCoordinate hazards.", parsed["prompt"])
        self.assertNotIn("profile", generator.json_task)

        legacy_markdown = (
            "# Prompt\n"
            "## Role\nCoordinate hazards.\n\n"
            "# Profile\n"
            "Be decisive.\n\n"
            "# Task\n"
            "Warn relevant responders."
        )
        parsed_markdown = _generator(
            "generator-2",
            contract=legacy_markdown,
        ).read_contract()
        self.assertTrue(
            parsed_markdown["prompt"].startswith(
                "## Behaviour and Domain Context\nBe decisive."
            )
        )
        self.assertEqual(
            parsed_markdown["task"],
            "Warn relevant responders.",
        )

    def test_builds_every_tool_before_ordered_docking_and_clears_stream(self):
        events: list[str] = []
        builder_prompts: list[str] = []

        def llm(payload):
            system = payload["system_message"]
            if "decision stage" in system:
                events.append("decision")
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Notify both responders.",
                        "reason": "Both responders require the warning.",
                    }
                }
            if "global Tool Planner" in system:
                events.append("planning")
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "agent-1",
                                "instruction": "Send the first warning.",
                            },
                            {
                                "tool_task_id": "GT2",
                                "receiver_id": "agent-2",
                                "instruction": "Send the second warning.",
                            },
                        ]
                    }
                }

            builder_prompts.append(payload["prompt"])
            build_number = len(builder_prompts)
            events.append(f"build:{build_number}")
            return {
                "tool": {
                    "receiver_id": f"agent-{build_number}",
                    "content": [{"message": f"warning-{build_number}"}],
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network("agent-1", "agent-2"),
            contract={
                "prompt": "Coordinate current hazards.",
                "profile": "Concise.",
                "task": "Warn relevant responders.",
            },
        )
        receivers = {
            receiver_id: _Receiver(receiver_id, events)
            for receiver_id in ("agent-1", "agent-2")
        }
        generator.latest_elements_from_ABM = receivers

        result = generator.dock_and_send()

        self.assertEqual(
            events,
            [
                "decision",
                "planning",
                "build:1",
                "build:2",
                "dock:agent-1",
                "dock:agent-2",
            ],
        )
        self.assertNotIn('"status": "built"', builder_prompts[0])
        self.assertIn('"message": "warning-1"', builder_prompts[1])
        self.assertEqual(result["tools_allowed"], 2)
        self.assertEqual(result["tools_rejected"], 0)
        self.assertNotIn("generation_pipeline", result)
        self.assertEqual(generator.internal_memory_stream, {})

    def test_no_action_skips_planning_and_flushes_claimed_inbox(self):
        calls = []

        def llm(payload):
            calls.append(payload)
            return {
                "decision": {
                    "status": "no_action",
                    "objective": None,
                    "reason": "No current warning requires delivery.",
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network("agent-1"),
        )
        generator.content_landing(
            {
                "sender_id": "sensor",
                "receiver_id": "generator-1",
                "content": [{"status": "normal"}],
            }
        )

        result = generator.dock_and_send()

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["tools_total"], 0)
        context = _decision_activation_context(calls[0]["prompt"])
        self.assertEqual(
            context["inbound_memory"],
            [
                'You received a message from "unknown" (element id: sensor). '
                'Content: {"status":"normal"}.'
            ],
        )
        self.assertEqual(generator.internal_memory_stream, {})
        self.assertEqual(generator.json_task["memory"], [])

    def test_consecutive_landings_append_in_arrival_order(self):
        generator = _generator("generator-1")

        first = generator.content_landing(
            {
                "sender_id": "sensor-a",
                "narrative": "First report",
                "content": [{"status": "ok"}],
            }
        )
        second = generator.content_landing(
            {
                "sender_id": "sensor-b",
                "narrative": "Second report",
                "content": [{"status": "high"}],
            }
        )

        memory = generator.json_task["memory"]
        self.assertEqual(len(memory), 2)
        self.assertEqual([record["sequence"] for record in memory], [1, 2])
        self.assertEqual(memory[0], first)
        self.assertEqual(memory[1], second)
        self.assertEqual(memory[0]["docking_narrative"], "First report")
        self.assertEqual(memory[0]["sender_id"], "sensor-a")

    def test_landing_inputs_views_and_snapshots_cannot_mutate_prompt_memory(self):
        for target in ("input", "receipt", "mirror", "snapshot", "replace_mirror"):
            with self.subTest(target=target):
                decision_prompts = []

                def llm(payload):
                    decision_prompts.append(payload["prompt"])
                    return {"decision": {"status": "no_action", "objective": None, "reason": "Noted."}}

                generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
                payload = {
                    "sender_id": "original-sender",
                    "narrative": "Original report",
                    "content": [{"message": "original", "nested": {"depth": 1}}],
                }
                receipt = generator.content_landing(payload)
                original = generator.pending_inbound_snapshot()
                views = {
                    "input": payload,
                    "receipt": receipt,
                    "mirror": generator.json_task["memory"][0],
                    "snapshot": generator.pending_inbound_snapshot()[0],
                }
                if target == "replace_mirror":
                    generator.json_task["memory"] = [{"sender_id": "injected"}]
                else:
                    view = views[target]
                    view["sender_id"] = "injected"
                    view["content"][0]["message"] = "tampered"
                    view["content"][0]["nested"]["depth"] = 99
                self.assertEqual(generator.pending_inbound_snapshot(), original)
                # A later arrival must never import the public view into storage.
                generator.content_landing({"sender_id": "later", "content": []})
                self.assertEqual(generator.pending_inbound_snapshot()[0], original[0])
                generator.dock_and_send()
                context = _decision_activation_context(decision_prompts[0])
                self.assertEqual(context["inbound_memory"][0], Generator._project_inbound_memory(original)[0])
                self.assertNotIn("tampered", decision_prompts[0])
                self.assertNotIn("injected", decision_prompts[0])

    def test_json_compatible_sender_id_is_detached_with_the_whole_record(self):
        generator = _generator("generator-1")
        sender_id = {"legacy": [12]}
        receipt = generator.content_landing({"sender_id": sender_id, "content": []})
        sender_id["legacy"].append(13)
        receipt["sender_id"]["legacy"].append(14)
        generator.json_task["memory"][0]["sender_id"]["legacy"].append(15)
        snapshot = generator.pending_inbound_snapshot()
        self.assertEqual(snapshot[0]["sender_id"], {"legacy": [12]})
        snapshot[0]["sender_id"]["legacy"].append(16)
        self.assertEqual(generator.pending_inbound_snapshot()[0]["sender_id"], {"legacy": [12]})

    def test_invalid_landing_does_not_mutate_inbox_mirror_or_sequence(self):
        invalid_payloads = [
            {"sender_id": float("nan"), "content": []},
            {"sender_id": float("inf"), "content": []},
            {"sender_id": object(), "content": []},
            {"sender_id": "sensor", "content": [{"bad": object()}]},
            {"sender_id": "sensor", "content": [{"bad": float("inf")}]},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                generator = _generator("generator-1")
                generator.content_landing({"sender_id": "first", "content": ["safe"]})
                before = json.loads(json.dumps(generator._pending_inbound))
                mirror = generator.json_task["memory"]
                with self.assertRaises(TypeError):
                    generator.content_landing(payload)
                self.assertEqual(generator._pending_inbound, before)
                self.assertIs(generator.json_task["memory"], mirror)
                self.assertEqual(mirror, before)
                self.assertEqual(generator._inbound_sequence, 1)
                next_record = generator.content_landing({"sender_id": "next", "content": []})
                self.assertEqual(next_record["sequence"], 2)

    def test_content_landing_return_is_detached_from_authoritative_inbox(self):
        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Report noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
        receipt = generator.content_landing(
            {
                "sender_id": "sensor",
                "narrative": "Original report",
                "content": [
                    {"message": "original", "meta": {"depth": 1}}
                ],
            }
        )
        self.assertEqual(receipt["sequence"], 1)
        self.assertEqual(
            receipt["content"],
            [{"message": "original", "meta": {"depth": 1}}],
        )

        receipt["docking_narrative"] = "tampered narrative"
        receipt["source_label"] = "tampered-label"
        receipt["sequence"] = 999
        receipt["content"][0]["message"] = "tampered message"
        receipt["content"][0]["meta"]["depth"] = 99
        receipt["content"].append({"injected": True})

        authoritative = generator.json_task["memory"][0]
        self.assertEqual(authoritative["docking_narrative"], "Original report")
        self.assertEqual(authoritative["source_label"], "unknown")
        self.assertEqual(authoritative["sequence"], 1)
        self.assertEqual(
            authoritative["content"],
            [{"message": "original", "meta": {"depth": 1}}],
        )
        self.assertEqual(
            generator._pending_inbound[0]["docking_narrative"],
            "Original report",
        )
        self.assertEqual(
            generator._pending_inbound[0]["content"][0]["message"],
            "original",
        )

        generator.dock_and_send()
        context = _decision_activation_context(decision_prompts[0])
        self.assertEqual(
            context["inbound_memory"],
            [
                'You received a message from "unknown" (element id: sensor). '
                'Narrative: "Original report". '
                'Content: {"message":"original","meta":{"depth":1}}.'
            ],
        )

    def test_exact_agent_attribution_uses_agent_type_and_docking_narrative(self):
        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Report noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        citizen = SimpleNamespace(
            id=12,
            element_type="Agent",
            agent_type="citizen",
            element_active=True,
            narrative="A cautious resident living near the river",
        )
        generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
        generator.latest_elements_from_ABM = {12: citizen, "generator-1": generator}

        generator.content_landing(
            {
                "sender_id": 12,
                "narrative": "Urgent infrastructure report",
                "content": [
                    {
                        "message": "The northern bridge is closed.",
                        "severity": "high",
                    }
                ],
            }
        )
        generator.dock_and_send()

        expected = (
            'You received a message from "citizen" (agent id: 12). '
            'Narrative: "Urgent infrastructure report". '
            'Content: {"message":"The northern bridge is closed.",'
            '"severity":"high"}.'
        )
        context = _decision_activation_context(decision_prompts[0])
        self.assertEqual(context["inbound_memory"], [expected])
        self.assertNotIn(
            "A cautious resident living near the river",
            decision_prompts[0],
        )

    def test_exact_generator_attribution_uses_element_type_and_docking_narrative(self):
        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Bulletin noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        peer = SimpleNamespace(
            id=7,
            element_type="Generator",
            element_active=True,
            narrative="Regional coordination service",
        )
        generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
        generator.latest_elements_from_ABM = {7: peer, "generator-1": generator}

        generator.content_landing(
            {
                "sender_id": 7,
                "narrative": "Regional service bulletin",
                "content": [{"message": "The clinic has reached capacity."}],
            }
        )
        generator.dock_and_send()

        expected = (
            'You received a message from "Generator" (generator id: 7). '
            'Narrative: "Regional service bulletin". '
            'Content: {"message":"The clinic has reached capacity."}.'
        )
        context = _decision_activation_context(decision_prompts[0])
        self.assertEqual(context["inbound_memory"], [expected])
        self.assertNotIn("Regional coordination service", decision_prompts[0])

    def test_inbound_content_rendering_rules(self):
        generator = _generator("generator-1")
        generator.content_landing(
            {"sender_id": "s1", "content": [{"severity": "high", "message": "one"}]}
        )
        generator.content_landing(
            {
                "sender_id": "s2",
                "narrative": "two items",
                "content": [{"x": 1}, {"y": 2}],
            }
        )
        generator.content_landing({"sender_id": "s3", "content": []})
        generator.content_landing(
            {
                "sender_id": "s4",
                "narrative": "",
                "content": [{"message": "no narrative"}],
            }
        )

        projected = generator.build_task_from_json_task()["inbound_memory"]
        self.assertEqual(
            projected,
            [
                'You received a message from "unknown" (element id: s1). '
                'Content: {"message":"one","severity":"high"}.',
                'You received a message from "unknown" (element id: s2). '
                'Narrative: "two items". Content: [{"x":1},{"y":2}].',
                'You received a message from "unknown" (element id: s3). '
                "Content: [].",
                'You received a message from "unknown" (element id: s4). '
                'Content: {"message":"no narrative"}.',
            ],
        )
        self.assertEqual(projected[0].count('"severity"'), 1)
        self.assertEqual(projected[0].count('"message"'), 1)

    def test_completed_invocations_flush_claimed_inbox(self):
        events: list[str] = []

        def llm(payload):
            system = payload["system_message"]
            if "decision stage" in system:
                events.append("decision")
                return {
                    "decision": {
                        "status": "no_action" if len(events) == 1 else "action_required",
                        "objective": None
                        if len(events) == 1
                        else "Send the warning.",
                        "reason": "Stage-driven reason.",
                    }
                }
            if "global Tool Planner" in system:
                events.append("planning")
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "agent-1",
                                "instruction": "Send the warning.",
                            }
                        ]
                    }
                }
            events.append("build")
            return {
                "tool": {
                    "receiver_id": "agent-1",
                    "content": [{"message": "warning"}],
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network("agent-1"),
        )

        generator.content_landing({"sender_id": "sensor", "content": [{"m": 1}]})
        generator.dock_and_send()
        self.assertEqual(generator.json_task["memory"], [])

        generator.content_landing({"sender_id": "sensor", "content": [{"m": 2}]})
        generator.dock_and_send()
        self.assertEqual(generator.json_task["memory"], [])

        # Handled builder failure: the activation still returns a complete
        # result dictionary, so the claimed batch is flushed.
        builder_calls = []

        def failing_builder(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Send the warning.",
                        "reason": "A warning is required.",
                    }
                }
            if "global Tool Planner" in payload["system_message"]:
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "agent-1",
                                "instruction": "Send the warning.",
                            }
                        ]
                    }
                }
            builder_calls.append(payload)
            return {"tool": {"receiver_id": "wrong", "content": []}}

        generator.llm = failing_builder
        generator.content_landing({"sender_id": "sensor", "content": [{"m": 3}]})
        with patch(
            "simulation_engine.sub_agents.generator_main.DEFAULT_RETRY_INITIAL_DELAY",
            0.0,
        ):
            rejected = generator.dock_and_send()
        self.assertEqual(rejected["tools_rejected"], 1)
        self.assertEqual(generator.json_task["memory"], [])

        # Handled docking failure: receiver missing from the element registry.
        def docking_failure_llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Send the warning.",
                        "reason": "A warning is required.",
                    }
                }
            if "global Tool Planner" in payload["system_message"]:
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "agent-1",
                                "instruction": "Send the warning.",
                            }
                        ]
                    }
                }
            return {
                "tool": {
                    "receiver_id": "agent-1",
                    "content": [{"message": "warning"}],
                }
            }

        generator.llm = docking_failure_llm
        generator.latest_elements_from_ABM = {}
        generator.content_landing({"sender_id": "sensor", "content": [{"m": 4}]})
        undelivered = generator.dock_and_send()
        self.assertEqual(undelivered["tools_rejected"], 1)
        self.assertEqual(
            undelivered["results"][-1]["reason"],
            "receiver_not_found",
        )
        self.assertEqual(generator.json_task["memory"], [])

    def test_tracking_survives_inbox_flush(self):
        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Only tracking is required.",
                    }
                }
            return {
                "tool_plan": {
                    "tasks": [],
                    "tracking_update": {
                        "trend_values": {"crime_rate": 10},
                        "snapshot": {"summary": "observed"},
                    },
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network={"connected_elements": []},
            contract=(
                "# Prompt\nMonitor.\n\n# Task\nAssess.\n\n# Tracking\n"
                "## Trend Tracking\nTrack crime_rate.\n\n"
                "## Snapshot Tracking\nMaintain the current interpretation."
            ),
        )
        generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}

        generator.content_landing(
            {"sender_id": "sensor", "content": [{"message": "input"}]}
        )
        result = generator.dock_and_send()

        self.assertEqual(generator.json_task["memory"], [])
        self.assertEqual(generator.internal_memory_stream, {})
        self.assertIsNotNone(generator.tracking_tool_box)
        self.assertTrue(result["tracking"]["trend"]["updated"])
        self.assertTrue(result["tracking"]["snapshot"]["updated"])
        self.assertEqual(
            generator.json_task["tracking"]["snapshot"]["content"]["values"],
            {"summary": "observed"},
        )
        self.assertEqual(
            generator.tracking_tool_box.raw_values_horizon[-1]["values"],
            {"crime_rate": 10},
        )
        self.assertEqual(
            generator.tracking_tool_box.snapshot("get")["values"],
            {"summary": "observed"},
        )

    def test_late_arrival_waits_for_the_next_invocation(self):
        decision_prompts: list[str] = []
        holder: dict[str, Generator] = {}

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                if len(decision_prompts) == 1:
                    holder["gen"].content_landing(
                        {"sender_id": "late-sender", "content": [{"message": "late"}]}
                    )
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
        holder["gen"] = generator

        generator.content_landing(
            {"sender_id": "early-sender", "content": [{"message": "early"}]}
        )
        generator.dock_and_send()

        self.assertIn("(element id: early-sender)", decision_prompts[0])
        self.assertNotIn("late-sender", decision_prompts[0])
        memory = generator.json_task["memory"]
        self.assertEqual(len(memory), 1)
        self.assertEqual(memory[0]["sender_id"], "late-sender")

        generator.dock_and_send()
        self.assertIn("(element id: late-sender)", decision_prompts[1])
        self.assertEqual(generator.json_task["memory"], [])

    def test_unexpected_exception_restores_claimed_batch_before_late_arrivals(self):
        generator = _generator(
            "generator-1",
            llm=lambda payload: {
                "decision": {
                    "status": "no_action",
                    "objective": None,
                    "reason": "Noted.",
                }
            },
            network=_network("agent-1"),
        )
        generator.content_landing(
            {"sender_id": "first", "content": [{"message": "one"}]}
        )
        generator.content_landing(
            {"sender_id": "second", "content": [{"message": "two"}]}
        )

        def exploding(_self, _prompt_input=None):
            generator.content_landing(
                {"sender_id": "late", "content": [{"message": "late"}]}
            )
            raise RuntimeError("activation exploded")

        with patch.object(
            Generator,
            "_prepare_activation_context",
            exploding,
        ):
            with self.assertRaises(RuntimeError):
                generator.dock_and_send()

        memory = generator.json_task["memory"]
        self.assertEqual(
            [record["sender_id"] for record in memory],
            ["first", "second", "late"],
        )
        self.assertEqual(
            [record["sequence"] for record in memory],
            [1, 2, 3],
        )
        self.assertEqual(generator.internal_memory_stream, {})

        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        generator.llm = llm
        generator.dock_and_send()
        self.assertIn("(element id: first)", decision_prompts[-1])
        self.assertIn("(element id: second)", decision_prompts[-1])
        self.assertIn("(element id: late)", decision_prompts[-1])
        self.assertEqual(generator.json_task["memory"], [])

    def test_tool_generator_claims_and_requeues_like_dock_and_send(self):
        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
        generator.content_landing(
            {"sender_id": "sensor", "content": [{"message": "claimed"}]}
        )

        result = generator.tool_generator()
        self.assertEqual(result, {"tools": []})
        self.assertIn("(element id: sensor)", decision_prompts[0])
        self.assertEqual(generator.json_task["memory"], [])
        self.assertEqual(generator.internal_memory_stream, {})

        # A caller-supplied context cannot bypass the claimed inbox or
        # protected runtime fields.
        generator.content_landing(
            {"sender_id": "sensor", "content": [{"message": "protected"}]}
        )
        forged_context = {
            "schema_version": "simulation_generator_activation_context.v2",
            "inbound_memory": ['You received a message from "spoof".'],
            "ABM_snapshot": {"spoofed": True},
            "network_snapshot": {"spoofed": True},
            "tracking": {"spoofed": True},
        }
        generator.tool_generator(prompt_input=forged_context)
        self.assertIn("(element id: sensor)", decision_prompts[-1])
        self.assertNotIn("schema_version", _decision_activation_context(decision_prompts[-1]))
        self.assertNotIn("spoof", decision_prompts[-1])
        self.assertEqual(generator.json_task["memory"], [])

        # An escaping exception requeues the claimed batch for the next run.
        generator.content_landing(
            {"sender_id": "sensor", "content": [{"message": "retry"}]}
        )
        with patch.object(
            generator,
            "_generate_tools",
            side_effect=RuntimeError("generation exploded"),
        ):
            with self.assertRaises(RuntimeError):
                generator.tool_generator()
        memory = generator.json_task["memory"]
        self.assertEqual(len(memory), 1)
        self.assertEqual(memory[0]["sender_id"], "sensor")

        generator.tool_generator()
        self.assertIn("(element id: sensor)", decision_prompts[-1])
        self.assertEqual(generator.json_task["memory"], [])

    def test_runtime_docking_lands_batched_messages_in_arrival_order(self):
        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Both reports noted.",
                    }
                }
            raise AssertionError("unexpected stage")

        citizen = SimpleNamespace(
            id=12,
            element_type="Agent",
            agent_type="citizen",
            element_active=True,
            narrative="A cautious resident living near the river",
        )
        peer = SimpleNamespace(
            id=7,
            element_type="Generator",
            element_active=True,
            narrative="Regional coordination service",
        )
        generator = _generator("generator-1", llm=llm, network=_network("agent-1"))
        registry = {"generator-1": generator, 12: citizen, 7: peer}
        generator.latest_elements_from_ABM = registry

        for payload in (
            runtime.DockingProtocol(
                sender_id=12,
                receiver_id="generator-1",
                element_type="tool",
                content=[
                    {
                        "message": "The northern bridge is closed.",
                        "severity": "high",
                    }
                ],
                narrative="Urgent infrastructure report",
            ),
            runtime.DockingProtocol(
                sender_id=7,
                receiver_id="generator-1",
                element_type="tool",
                content=[{"message": "The clinic has reached capacity."}],
                narrative="Regional service bulletin",
            ),
        ):
            docking = runtime.Docking_procedure(
                payload=payload,
                latest_elements_from_ABM=registry,
            )
            self.assertTrue(docking["success"])

        generator.dock_and_send()

        prompt = decision_prompts[0]
        first = (
            'You received a message from "citizen" (agent id: 12). '
            'Narrative: "Urgent infrastructure report". '
            'Content: {"message":"The northern bridge is closed.",'
            '"severity":"high"}.'
        )
        second = (
            'You received a message from "Generator" (generator id: 7). '
            'Narrative: "Regional service bulletin". '
            'Content: {"message":"The clinic has reached capacity."}.'
        )
        context = _decision_activation_context(prompt)
        self.assertEqual(context["inbound_memory"], [first, second])
        self.assertNotIn("A cautious resident living near the river", prompt)
        self.assertNotIn("Regional coordination service", prompt)
        self.assertEqual(generator.json_task["memory"], [])

    def test_failed_builder_continues_and_successful_tool_still_docks(self):
        events: list[str] = []
        builder_attempts = 0

        def llm(payload):
            nonlocal builder_attempts
            system = payload["system_message"]
            if "decision stage" in system:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Send both notices.",
                        "reason": "Both notices are required.",
                    }
                }
            if "global Tool Planner" in system:
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "agent-1",
                                "instruction": "Send notice one.",
                            },
                            {
                                "tool_task_id": "GT2",
                                "receiver_id": "agent-2",
                                "instruction": "Send notice two.",
                            },
                        ]
                    }
                }
            builder_attempts += 1
            current_context = json.loads(
                payload["prompt"].split(
                    "Build the tool for the current Generator Tool Plan task.",
                    1,
                )[1]
                .split("Return:", 1)[0]
                .strip()
            )
            current_id = current_context["current_tool_task"]["tool_task_id"]
            events.append(f"build:{current_id}")
            if current_id == "GT1":
                return {"tool": {"receiver_id": "wrong", "content": []}}
            return {
                "tool": {
                    "receiver_id": "agent-2",
                    "content": [{"message": "notice two"}],
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network("agent-1", "agent-2"),
        )
        generator.latest_elements_from_ABM = {
            "agent-1": _Receiver("agent-1", events),
            "agent-2": _Receiver("agent-2", events),
        }

        with patch(
            "simulation_engine.sub_agents.generator_main.DEFAULT_RETRY_INITIAL_DELAY",
            0.0,
        ):
            result = generator.dock_and_send()

        self.assertEqual(builder_attempts, 4)
        self.assertEqual(events[-1], "dock:agent-2")
        self.assertEqual(result["tools_allowed"], 1)
        self.assertEqual(result["tools_rejected"], 1)
        self.assertEqual(
            result["results"][0]["reason"],
            "generator_stage_failed:tool_builder",
        )
        self.assertEqual(generator.internal_memory_stream, {})

    def test_generator_has_no_managed_lifecycle_runtime(self):
        generator = _generator("generator-1")
        self.assertFalse(hasattr(generator, "lifecycle_runtime"))
        self.assertTrue(generator.element_active)

    def test_generator_abm_access_defaults_and_legacy_values(self):
        self.assertEqual(_generator("generator-1").abm_snapshot_access, "none")
        self.assertEqual(normalize_generator_abm_access("full"), "all")
        self.assertEqual(normalize_generator_abm_access("personal"), "local")
        self.assertEqual(normalize_generator_abm_access("none"), "none")
        self.assertEqual(normalize_generator_abm_access("invalid"), "none")

    def test_local_abm_is_resolved_for_each_activation_and_fails_closed(self):
        prompts: list[str] = []
        resolver_calls: list[tuple[str, str, str]] = []

        def llm(payload):
            prompts.append(payload["prompt"])
            return {
                "decision": {
                    "status": "no_action",
                    "objective": None,
                    "reason": "Context captured.",
                }
            }

        def resolver(generator_id, mode, sender_id):
            resolver_calls.append((generator_id, mode, sender_id))
            return {
                "agent-a": {"subgrid": 2},
                "agent-b": {"subgrid": 8},
            }.get(sender_id)

        generator = _generator(
            "generator-1",
            llm=llm,
            ABM_snapshot={"subgrid": "stale"},
            abm_snapshot_access="local",
        )
        generator.configure_abm_snapshot_access("local", resolver)

        generator.content_landing(
            {"sender_id": "agent-a", "content": [{"message": "first"}]}
        )
        generator.dock_and_send()
        self.assertIn('"subgrid": 2', prompts[-1])

        generator.content_landing(
            {"sender_id": "agent-b", "content": [{"message": "second"}]}
        )
        generator.tool_generator()
        self.assertIn('"subgrid": 8', prompts[-1])

        generator.content_landing(
            {"sender_id": "missing-agent", "content": [{"message": "third"}]}
        )
        generator.dock_and_send()
        self.assertIn('"sender_id": "missing-agent"', prompts[-1])
        self.assertIn('"snapshot": null', prompts[-1])
        self.assertIsNone(generator.ABM_snapshot["sender_snapshots"][0]["snapshot"])
        self.assertEqual(
            resolver_calls,
            [
                ("generator-1", "local", "agent-a"),
                ("generator-1", "local", "agent-b"),
                ("generator-1", "local", "missing-agent"),
            ],
        )

    def test_generator_network_snapshot_is_always_personalized_and_minimal(self):
        generator = _generator("generator-1")
        result = generator.update_network_snapshot_to_json_task(
            {
                "connected_elements": [
                    {"id": "peer", "attributes": {"narrative": ""}},
                    {"id": "reviewer", "attributes": {"narrative": ""}},
                ],
            }
        )

        snapshot = result["network_snapshot"]
        self.assertNotIn("access_scope", snapshot)
        self.assertNotIn("network_snapshot", snapshot)
        self.assertNotIn("routing_layers", snapshot)
        self.assertEqual(
            generator._visible_receivers(snapshot),
            ["peer", "reviewer"],
        )
        self.assertEqual(
            generator._routing_allowed("agent-a"),
            (False, "receiver_not_allowed_by_snapshot"),
        )

    def test_tracking_contract_is_dynamic_without_version_bump(self):
        disabled = _generator(
            "generator-disabled",
            contract={"prompt": "Monitor.", "task": "Assess."},
        )
        self.assertIsNone(disabled.tracking_tool_box)
        self.assertNotIn("tracking", disabled.json_task)
        self.assertNotIn("tracking", disabled.build_task_from_json_task())

        trend = _generator(
            "generator-trend",
            contract=(
                "# Prompt\nMonitor.\n\n"
                "# Task\nAssess.\n\n"
                "# Tracking\n"
                "## Trend Tracking\nTrack crime_rate."
            ),
        )
        context = trend.build_task_from_json_task()
        self.assertEqual(
            context["schema_version"],
            "simulation_generator_activation_context.v3",
        )
        self.assertEqual(set(context["tracking"]), {"trend"})
        self.assertEqual(
            trend.tracking_directives,
            {"trend": "Track crime_rate."},
        )

        both = _generator(
            "generator-both",
            contract={
                "prompt": "Monitor.",
                "task": "Assess.",
                "tracking": {
                    "trend": {
                        "enabled": True,
                        "directive": "Track crime_rate.",
                    },
                    "snapshot": {
                        "enabled": True,
                        "directive": "Maintain current interpretation.",
                    },
                },
            },
        )
        self.assertEqual(
            set(both.build_task_from_json_task()["tracking"]),
            {"trend", "snapshot"},
        )

        materialized = _generator(
            "generator-materialized",
            contract={
                "prompt": "Monitor.",
                "task": "Assess.",
                "tracking_directives": {
                    "trend": "Track crime_rate.",
                },
            },
        )
        self.assertEqual(
            set(materialized.build_task_from_json_task()["tracking"]),
            {"trend"},
        )

    def test_no_action_tracking_persists_for_the_next_activation(self):
        planner_values = iter(
            [
                (10, {"summary": "first"}),
                (15, {"summary": "second"}),
            ]
        )
        decision_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                decision_prompts.append(payload["prompt"])
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "Only tracking is required.",
                    }
                }
            crime_rate, snapshot = next(planner_values)
            return {
                "tool_plan": {
                    "tasks": [],
                    "tracking_update": {
                        "trend_values": {"crime_rate": crime_rate},
                        "snapshot": snapshot,
                    },
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network={"connected_elements": []},
            contract=(
                "# Prompt\nMonitor.\n\n"
                "# Task\nTake no outbound action.\n\n"
                "# Tracking\n"
                "## Trend Tracking\nTrack crime_rate.\n\n"
                "## Snapshot Tracking\nMaintain the current interpretation."
            ),
        )

        generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}
        first = generator.dock_and_send()
        generator.ABM_snapshot_temporal = {"decision_point": 2, "tick": 1}
        second = generator.dock_and_send()

        self.assertEqual(first["tools_total"], 0)
        self.assertEqual(first["tracking"]["snapshot"]["content"]["values"], {"summary": "first"})
        self.assertIn('"DP_assignment": 1', decision_prompts[1])
        self.assertIn('"summary": "first"', decision_prompts[1])
        self.assertEqual(
            second["tracking"]["trend"]["content"]["long_horizon"]["values"],
            {"crime_rate": "increased"},
        )
        self.assertEqual(second["tools_rejected"], 0)

    def test_tool_plan_tracking_schema_is_exact_and_checkbox_derived(self):
        trend = _generator(
            "generator-trend",
            contract={
                "prompt": "Monitor.",
                "task": "Assess.",
                "tracking_directives": {"trend": "Track numerical values."},
            },
        )
        valid = trend._validate_tool_plan(
            {
                "tool_plan": {
                    "tasks": [],
                    "tracking_update": {
                        "trend_values": {
                            "crime_rate": 14.5,
                            "reported_incidents": 3,
                        }
                    },
                }
            },
            [],
            decision_status="no_action",
            tracking_channels=("trend",),
        )
        self.assertEqual(
            set(valid["tracking_update"]),
            {"trend_values"},
        )

        with self.assertRaises(GeneratorValidationError):
            trend._validate_tool_plan(
                {
                    "tool_plan": {
                        "tasks": [],
                        "tracking_update": {
                            "trend_values": {"crime_rate": 14.5},
                            "snapshot": {"summary": "unauthorized"},
                        },
                    }
                },
                [],
                decision_status="no_action",
                tracking_channels=("trend",),
            )

        disabled = _generator(
            "generator-disabled",
            contract={"prompt": "Monitor.", "task": "Assess."},
        )
        with self.assertRaises(GeneratorValidationError):
            disabled._validate_tool_plan(
                {
                    "tool_plan": {
                        "tasks": [],
                        "tracking_update": {
                            "trend_values": {"crime_rate": 14.5}
                        },
                    }
                },
                [],
                decision_status="no_action",
            )

    def test_tracking_channels_fail_independently(self):
        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "No outbound action.",
                    }
                }
            return {
                "tool_plan": {
                    "tasks": [],
                    "tracking_update": {
                        "trend_values": "not numerical",
                        "snapshot": None,
                    },
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network={"connected_elements": []},
            contract=(
                "# Prompt\nMonitor.\n\n# Task\nAssess.\n\n# Tracking\n"
                "## Trend Tracking\nTrack crime_rate.\n\n"
                "## Snapshot Tracking\nMaintain a snapshot."
            ),
        )
        generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}

        result = generator.dock_and_send()

        self.assertTrue(result["tracking"]["trend"]["updated"])
        self.assertEqual(
            generator.tracking_tool_box.raw_values_horizon[-1]["values"],
            "could not be gathered",
        )
        self.assertFalse(result["tracking"]["snapshot"]["updated"])
        self.assertIn("required", result["tracking"]["snapshot"]["error"])
        self.assertEqual(result["tools_rejected"], 0)

    def test_missing_trusted_DP_does_not_mutate_tracking(self):
        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "no_action",
                        "objective": None,
                        "reason": "No outbound action.",
                    }
                }
            return {
                "tool_plan": {
                    "tasks": [],
                    "tracking_update": {
                        "trend_values": {"crime_rate": 10}
                    },
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network={"connected_elements": []},
            contract=(
                "# Prompt\nMonitor.\n\n# Task\nAssess.\n\n# Tracking\n"
                "## Trend Tracking\nTrack crime_rate."
            ),
        )

        generator.ABM_snapshot_temporal = {"decision_point": None, "tick": None}
        with self.assertRaisesRegex(GeneratorValidationError, "both are required"):
            generator.dock_and_send()
        self.assertEqual(generator.tracking_tool_box.raw_values_horizon, [])

    def test_tracking_update_is_not_exposed_to_tool_builders(self):
        builder_prompts: list[str] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Notify the receiver.",
                        "reason": "A notification is required.",
                    }
                }
            if "global Tool Planner" in payload["system_message"]:
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "agent-1",
                                "instruction": "Send the current warning.",
                            }
                        ],
                        "tracking_update": {
                            "trend_values": {"crime_rate": 10}
                        },
                    }
                }
            builder_prompts.append(payload["prompt"])
            return {
                "tool": {
                    "receiver_id": "agent-1",
                    "content": [{"message": "warning"}],
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network={
                "connected_elements": [
                    {"id": "agent-1", "attributes": {"narrative": ""}}
                ]
            },
            contract=(
                "# Prompt\nMonitor.\n\n# Task\nNotify.\n\n# Tracking\n"
                "## Trend Tracking\nTrack crime_rate."
            ),
        )
        generator.latest_elements_from_ABM = {
            "agent-1": _Receiver("agent-1", [])
        }
        generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}

        result = generator.dock_and_send()

        self.assertEqual(result["tools_allowed"], 1)
        self.assertTrue(result["tracking"]["trend"]["updated"])
        self.assertEqual(len(builder_prompts), 1)
        self.assertNotIn("tracking_update", builder_prompts[0])


def _tasks(count: int, receiver_ids: list[str]) -> list[dict]:
    """Synthetic GT1..GTn rows cycling over the supplied receivers."""
    return [
        {
            "tool_task_id": f"GT{index}",
            "receiver_id": receiver_ids[(index - 1) % len(receiver_ids)],
            "instruction": f"Send synthetic message {index}.",
        }
        for index in range(1, count + 1)
    ]


class GeneratorTaskLimitTests(unittest.TestCase):
    """The configured max_tool_tasks controls the Generator task limit."""

    def test_validator_boundary_matrix(self):
        from simulation_engine.sub_agents.generator_settings import (
            DEFAULT_GENERATOR_MAX_TOOL_TASKS,
            validate_generator_task_limit,
        )

        self.assertEqual(DEFAULT_GENERATOR_MAX_TOOL_TASKS, 50)
        # Missing key -> default at each typed boundary is exercised by the
        # editor/freeze tests; the validator itself rejects explicit values.
        self.assertEqual(validate_generator_task_limit(1, generator_id="g"), 1)
        self.assertEqual(validate_generator_task_limit(150, generator_id="g"), 150)
        self.assertEqual(
            validate_generator_task_limit(9007199254740993, generator_id="g"),
            9007199254740993,
        )
        for bad in (None, True, False, 1.5, 0, -3, "100"):
            with self.assertRaises(ValueError):
                validate_generator_task_limit(bad, generator_id="g")

    def test_constructor_validates_and_keeps_exact_large_integers(self):
        self.assertEqual(Generator("g").max_tool_tasks, 50)
        self.assertEqual(
            Generator("g", max_tool_tasks=9007199254740993).max_tool_tasks,
            9007199254740993,
        )
        for bad in (None, True, 1.5, 0, -3):
            with self.assertRaises(ValueError):
                Generator("g", max_tool_tasks=bad)

    def test_configured_limit_matrix_in_validator(self):
        # legacy default 50: accept 50, reject 51
        legacy = _generator("g-legacy")
        receivers = [str(index) for index in range(1, 201)]
        legacy._validate_tool_plan(
            {"tool_plan": {"tasks": _tasks(50, receivers[:50])}},
            receivers[:50],
        )
        with self.assertRaises(GeneratorValidationError):
            legacy._validate_tool_plan(
                {"tool_plan": {"tasks": _tasks(51, receivers[:51])}},
                receivers[:51],
            )
        # 100: accept 100, reject 101
        limit_100 = _generator("g-100", max_tool_tasks=100)
        limit_100._validate_tool_plan(
            {"tool_plan": {"tasks": _tasks(100, receivers[:100])}},
            receivers[:100],
        )
        with self.assertRaises(GeneratorValidationError):
            limit_100._validate_tool_plan(
                {"tool_plan": {"tasks": _tasks(101, receivers)}},
                receivers,
            )
        # 150: accept 101 and 150, reject 151
        limit_150 = _generator("g-150", max_tool_tasks=150)
        for accepted in (101, 150):
            limit_150._validate_tool_plan(
                {"tool_plan": {"tasks": _tasks(accepted, receivers)}},
                receivers,
            )
        with self.assertRaises(GeneratorValidationError):
            limit_150._validate_tool_plan(
                {"tool_plan": {"tasks": _tasks(151, receivers * 2)}},
                receivers * 2,
            )
        # 1: accept exactly one, reject two
        limit_1 = _generator("g-1", max_tool_tasks=1)
        limit_1._validate_tool_plan(
            {"tool_plan": {"tasks": _tasks(1, ["a"])}}, ["a"]
        )
        with self.assertRaises(GeneratorValidationError):
            limit_1._validate_tool_plan(
                {"tool_plan": {"tasks": _tasks(2, ["a", "b"])}}, ["a", "b"]
            )

    def test_no_action_still_requires_empty_list_and_tracking_uses_no_slot(self):
        generator = _generator("g-tracked", max_tool_tasks=1)
        with self.assertRaises(GeneratorValidationError):
            generator._validate_tool_plan(
                {"tool_plan": {"tasks": _tasks(1, ["a"])}},
                ["a"],
                decision_status="no_action",
            )
        # An empty no_action plan can still update tracking: zero task slots.
        plan = generator._validate_tool_plan(
            {
                "tool_plan": {
                    "tasks": [],
                    "tracking_update": {"trend_values": {"rate": 1}},
                }
            },
            [],
            decision_status="no_action",
            tracking_channels=("trend",),
        )
        self.assertEqual(plan["tasks"], [])
        self.assertEqual(plan["tracking_update"], {"trend_values": {"rate": 1}})

    def test_planner_context_exposes_configured_limit(self):
        planning_prompts: list[dict] = []

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Notify.",
                        "reason": "Required.",
                    }
                }
            if "global Tool Planner" in payload["system_message"]:
                planning_prompts.append(payload)
                return {"tool_plan": {"tasks": _tasks(1, ["agent-1"])}}
            return {
                "tool": {
                    "receiver_id": "agent-1",
                    "content": [{"message": "warning"}],
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network("agent-1"),
            max_tool_tasks=7,
        )
        result = generator.tool_generator()
        self.assertEqual(len(result["tools"]), 1)
        context = json.loads(
            planning_prompts[0]["prompt"].split(
                "CURRENT GENERATOR PLANNING CONTEXT", 1
            )[1].split("Return only:", 1)[0]
        )
        self.assertEqual(context["max_tool_tasks"], 7)
        self.assertIn(
            "max_tool_tasks in the context bounds the outbound tasks",
            planning_prompts[0]["prompt"],
        )

    def test_oversized_plan_exhausts_repair_before_any_tool_builder(self):
        builder_calls: list[int] = []
        receivers = [str(index) for index in range(1, 53)]

        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Notify everyone.",
                        "reason": "Required.",
                    }
                }
            if "global Tool Planner" in payload["system_message"]:
                # Always 51 tasks: exceeds the configured limit of 50 so every
                # repair attempt fails.
                return {"tool_plan": {"tasks": _tasks(51, receivers)}}
            builder_calls.append(1)
            return {"tool": {"receiver_id": "1", "content": [{"message": "x"}]}}

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network(*receivers),
            max_tool_tasks=50,
        )
        docked: list[str] = []
        generator.latest_elements_from_ABM = {
            receiver: _Receiver(receiver, docked) for receiver in receivers
        }

        with patch(
            "simulation_engine.sub_agents.generator_main.DEFAULT_RETRY_INITIAL_DELAY",
            0.0,
        ):
            result = generator.dock_and_send()

        self.assertEqual(builder_calls, [])
        self.assertEqual(docked, [])
        self.assertEqual(result["tools_allowed"], 0)
        # The one rejection is the exhausted tool_planning stage itself.
        self.assertEqual(result["tools_rejected"], 1)
        rejection = result["results"][0]["generation_error"]
        self.assertEqual(rejection["stage"], "tool_planning")
        self.assertIn("planned 51 tasks", rejection["error"])
        self.assertIn("1 through 50", rejection["error"])

    def test_authorized_all_broadcast_counts_one_task(self):
        def llm(payload):
            if "decision stage" in payload["system_message"]:
                return {
                    "decision": {
                        "status": "action_required",
                        "objective": "Broadcast once.",
                        "reason": "Identical content for all.",
                    }
                }
            if "global Tool Planner" in payload["system_message"]:
                return {
                    "tool_plan": {
                        "tasks": [
                            {
                                "tool_task_id": "GT1",
                                "receiver_id": "ALL",
                                "instruction": "Send the identical warning.",
                            }
                        ]
                    }
                }
            return {
                "tool": {
                    "receiver_id": "ALL",
                    "content": [{"message": "identical warning"}],
                }
            }

        generator = _generator(
            "generator-1",
            llm=llm,
            network=_network("agent-1", "agent-2"),
            max_tool_tasks=1,
        )
        events: list[str] = []
        generator.latest_elements_from_ABM = {
            receiver: _Receiver(receiver, events)
            for receiver in ("agent-1", "agent-2")
        }

        result = generator.dock_and_send()

        # One ALL task counts once against the limit of 1 (the plan was
        # accepted; two receivers landed the identical broadcast) and the
        # docking rows show a single broadcast_all delivery set.
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue(
            all(row["reason"] == "broadcast_all" for row in result["results"])
        )
        self.assertEqual(sorted(events), ["dock:agent-1", "dock:agent-2"])


if __name__ == "__main__":
    unittest.main()
