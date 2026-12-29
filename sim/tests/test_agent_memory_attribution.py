"""Attribution-first regression tests for Agent Memory inbound provenance.

Covers sender role/kind capture at landing, typed-ID resolution, the dedicated
prompt renderer, summary-worker input attribution, and the separation between
prompt text and Reflection content.
"""

from __future__ import annotations

import json
import re
import unittest

from simulation_engine.runtime.simulation_engine_v1_active_dev import (
    Agent,
    DockingProtocol,
)
from simulation_engine.sub_agents.agent_memory import (
    AgentMemoryValidationError,
    Memory,
    validate_reasoning_memory_context,
)
from simulation_engine.sub_agents.agent_summary import (
    SUMMARY_CATEGORIES,
    SUMMARY_SCHEMA_VERSION,
)

FLOOD_MESSAGE = "My street is flooded. I cannot reach the clinic."


def _answer(
    task_id: str,
    ordinal: int,
    *,
    raw: str,
    assignment: str = "Choose a route.",
) -> dict:
    return {
        "task_id": task_id,
        "task_ordinal": ordinal,
        "answer_slot_id": "slot_" + str(ordinal) * 24,
        "kind": "question",
        "title": f"Choice {ordinal}",
        "assignment": assignment,
        "answer": {
            "key": f"K{ordinal}",
            "label": f"Label {ordinal}",
            "raw": raw,
        },
    }


def _flood_memory() -> Memory:
    memory = Memory(
        element_id=24,
        profile={"role": "resident"},
        tokens_limit=10_000,
        summarize=False,
    )
    memory.append_inbound(
        source_id=12,
        source_type="Agent",
        source_agent_type="citizen",
        narrative="Flood warning",
        content=[{"message": FLOOD_MESSAGE, "severity": "high"}],
        decision_point=3,
        tick=1,
        message_id="report-1",
    )
    return memory


class InboundAttributionTests(unittest.TestCase):
    def test_received_message_keeps_role_and_docking_narrative(self) -> None:
        memory = _flood_memory()
        result = memory.events[0]
        self.assertEqual(
            result["source"],
            {"element_id": 12, "element_type": "Agent", "agent_type": "citizen"},
        )
        self.assertEqual(result["content"]["narrative"], "Flood warning")
        self.assertEqual(
            result["content"]["items"],
            [{"message": FLOOD_MESSAGE, "severity": "high"}],
        )
        self.assertEqual(result["authority"], "reported")

        # Defensive ownership: mutating returned events cannot alter storage.
        result["source"]["agent_type"] = "changed"
        result["content"]["items"][0]["message"] = "changed"
        view = memory.freeze_view(decision_point=4, tick=1)
        self.assertEqual(
            view["entries"][0]["prompt_text"],
            "[M1] Received from \"citizen\" (agent id: 12) at DP3/T1.\n"
            "Narrative: \"Flood warning\".\n"
            "Content: {\"message\":\"" + FLOOD_MESSAGE + "\",\"severity\":\"high\"}",
        )
        self.assertEqual(view["entries"][0]["event_type"], "inbound_message")
        self.assertEqual(view["entries"][0]["authority"], "reported")
        self.assertEqual(
            memory.events[0]["source"]["agent_type"],
            "citizen",
        )

    def test_first_person_stays_inside_the_attributed_report(self) -> None:
        view = _flood_memory().freeze_view(decision_point=4, tick=1)
        prompt = view["entries"][0]["prompt_text"]
        self.assertIn('Received from "citizen" (agent id: 12)', prompt)
        self.assertIn("My street is flooded", prompt)
        # Perspective markers stay inside the quoted content, never re-owned.
        self.assertNotIn("Your street", prompt)
        self.assertNotIn("Your previous decision", prompt)

    def test_generator_sender_identified_in_retrieval_and_summary_input(self) -> None:
        memory = Memory(element_id=24, profile={}, tokens_limit=10_000, summarize=False)
        memory.append_inbound(
            source_id=7,
            source_type="Generator",
            narrative="Clinic bulletin",
            content=[{"message": "The clinic has reached capacity."}],
            decision_point=3,
            tick=1,
            message_id="gen-1",
        )
        view = memory.freeze_view(decision_point=4, tick=1)
        self.assertEqual(
            view["entries"][0]["prompt_text"],
            "[M1] Received from \"Generator\" (generator id: 7) at DP3/T1.\n"
            "Narrative: \"Clinic bulletin\".\n"
            "Content: {\"message\":\"The clinic has reached capacity.\"}",
        )
        semantic = memory._semantic_memory_unit(memory._units_for_cut(1)[0])
        self.assertEqual(semantic["event_type"], "inbound_message")
        self.assertEqual(semantic["authority"], "reported")
        self.assertIn('Received from "Generator" (generator id: 7)', semantic["text"])
        self.assertIn("The clinic has reached capacity.", semantic["text"])

    def test_full_content_survives_compact_rendering(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10_000, summarize=False)
        items = [
            {"nested": {"zones": ["north", "south"]}, "note": 'He said "no"\nand left.'},
            "It is not the case that the bridge is open.",
            {"message": "Second item."},
        ]
        memory.append_inbound(
            source_id=5,
            source_type="Agent",
            source_agent_type="scout",
            narrative="Multi-part report",
            content=items,
            decision_point=1,
            tick=1,
        )
        view = memory.freeze_view(decision_point=2, tick=1)
        prompt = view["entries"][0]["prompt_text"]
        expected = json.dumps(
            items, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        self.assertIn("Content: " + expected, prompt)
        self.assertIn("\\n", prompt)  # newline survives as escaped JSON
        self.assertIn("not the case", prompt)

    def test_empty_content_renders_empty_list(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10_000, summarize=False)
        memory.append_inbound(
            source_id=2,
            source_type="signal",
            narrative="",
            content=[],
            decision_point=1,
            tick=1,
        )
        view = memory.freeze_view(decision_point=2, tick=1)
        self.assertTrue(view["entries"][0]["prompt_text"].endswith("Content: []"))

    def test_legacy_source_without_role_renders_agent_and_id(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10_000, summarize=False)
        memory.append_inbound(
            source_id=12,
            source_type="Agent",
            content=["Old report."],
            decision_point=1,
            tick=1,
        )
        event = memory.events[0]
        self.assertNotIn("agent_type", event["source"])
        view = memory.freeze_view(decision_point=2, tick=1)
        self.assertTrue(
            view["entries"][0]["prompt_text"].startswith(
                '[M1] Received from "Agent" (agent id: 12) at DP1/T1.'
            )
        )

    def test_source_role_validation(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10, summarize=False)
        with self.assertRaises(AgentMemoryValidationError):
            memory.append_inbound(
                source_id=7,
                source_type="Generator",
                source_agent_type="clinic",
                content=["x"],
            )
        with self.assertRaises(AgentMemoryValidationError):
            memory.append_inbound(
                source_id=7,
                source_type="Agent",
                source_agent_type="   ",
                content=["x"],
            )

    def test_replay_rejects_conflicting_provenance(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10_000, summarize=False)
        first = memory.append_inbound(
            source_id=12,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Flood warning",
            content=[{"message": FLOOD_MESSAGE}],
            decision_point=1,
            tick=1,
            message_id="report-1",
        )
        self.assertTrue(first["appended"])
        replay = memory.append_inbound(
            source_id=12,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Flood warning",
            content=[{"message": FLOOD_MESSAGE}],
            decision_point=1,
            tick=1,
            message_id="report-1",
        )
        self.assertFalse(replay["appended"])
        self.assertEqual(replay["memory_count"], 1)

        with self.assertRaises(AgentMemoryValidationError):
            memory.append_inbound(
                source_id=12,
                source_type="Agent",
                source_agent_type="official",  # conflicting provenance
                narrative="Flood warning",
                content=[{"message": FLOOD_MESSAGE}],
                decision_point=1,
                tick=1,
                message_id="report-1",
            )
        with self.assertRaises(AgentMemoryValidationError):
            memory.append_inbound(
                source_id=12,
                source_type="Agent",
                source_agent_type="citizen",
                narrative="Flood warning",
                content=[{"message": "changed"}],  # conflicting content
                decision_point=1,
                tick=1,
                message_id="report-1",
            )

    def test_payload_and_view_mutations_cannot_reach_storage(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10_000, summarize=False)
        payload = {"message": FLOOD_MESSAGE}
        memory.append_inbound(
            source_id=3,
            source_type="Agent",
            source_agent_type="citizen",
            content=[payload],
            decision_point=1,
            tick=1,
        )
        payload["message"] = "changed-after-landing"
        view = memory.freeze_view(decision_point=2, tick=1)
        view["entries"][0]["prompt_text"] = "tampered"
        self.assertIn(FLOOD_MESSAGE, memory.events[0]["content"]["items"][0]["message"])
        fresh = memory.freeze_view(decision_point=2, tick=1)
        self.assertIn(FLOOD_MESSAGE, fresh["entries"][0]["prompt_text"])


class TypedAndFrozenViewTests(unittest.TestCase):
    def test_typed_ids_resolve_separately_and_render_distinctly(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=10_000, summarize=False)
        memory.append_inbound(
            source_id=12,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Numeric id",
            content=["a"],
            decision_point=1,
            tick=1,
        )
        memory.append_inbound(
            source_id="12",
            source_type="signal",
            narrative="String id",
            content=["b"],
            decision_point=1,
            tick=2,
        )
        events = memory.events
        self.assertIsInstance(events[0]["source"]["element_id"], int)
        self.assertIsInstance(events[1]["source"]["element_id"], str)
        view = memory.freeze_view(decision_point=2, tick=1)
        self.assertIn('(agent id: 12) at DP1/T1', view["entries"][0]["prompt_text"])
        self.assertIn('(element id: "12") at DP1/T2', view["entries"][1]["prompt_text"])

    def test_late_message_cannot_enter_frozen_cut(self) -> None:
        memory = _flood_memory()
        frozen = memory.freeze_view(decision_point=4, tick=1)
        self.assertEqual(frozen["cut"]["through_sequence"], 1)
        memory.append_inbound(
            source_id=13,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Late arrival",
            content=["late"],
            decision_point=4,
            tick=1,
            message_id="late-1",
        )
        refrozen = memory.freeze_view(decision_point=4, tick=1, through_sequence=1)
        self.assertEqual(refrozen["entries"], frozen["entries"])
        self.assertEqual(refrozen["memory_count"], 1)

    def test_bounded_selection_still_applies_to_longer_entries(self) -> None:
        memory = Memory(element_id=1, profile={}, tokens_limit=4, summarize=False)
        memory.append_inbound(
            source_id=12,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Flood warning",
            content=[{"message": FLOOD_MESSAGE, "severity": "high"}],
            decision_point=1,
            tick=1,
        )
        view = memory.freeze_view(decision_point=2, tick=1)
        self.assertEqual(view["entries"], [])
        self.assertEqual(view["omitted_unit_ids"], ["ME1"])
        self.assertEqual(view["omitted_event_ids"], ["ME1"])
        self.assertTrue(view["degraded"])
        self.assertEqual(view["degraded_reason"], "token_budget_omission")
        self.assertTrue(view["limit_respected"])

    def test_reasoning_projection_keeps_four_field_entries(self) -> None:
        memory = _flood_memory()
        memory.append_outbound_delivery(
            target_id=7,
            content=[{"message": "Please arrange assistance."}],
            delivered=False,
            reason="receiver_not_found",
            decision_context_id="ctx_dp3_tick1_" + "a" * 32,
            source_task_id="T1",
            tool_task_id="TP1",
            decision_point=3,
            tick=1,
        )
        view = memory.freeze_view(decision_point=4, tick=1)
        records = view["previous_decision_points"]
        self.assertEqual([record["decision_point"] for record in records], [3])
        entries = records[0]["memory_entries"]
        self.assertEqual([entry["memory_id"] for entry in entries], ["M1", "M2"])
        for entry in entries:
            self.assertEqual(
                set(entry),
                {"memory_id", "event_type", "authority", "prompt_text"},
            )
        self.assertTrue(entries[0]["prompt_text"].startswith("[M1] Received from"))
        self.assertTrue(entries[1]["prompt_text"].startswith("[M2] Your outbound"))

    def test_reflection_text_and_event_linkage_remain_valid(self) -> None:
        memory = _flood_memory()
        view = memory.freeze_view(decision_point=4, tick=1)
        entry = view["entries"][0]
        self.assertEqual(entry["memory_event_id"], "ME1")
        self.assertEqual(entry["reflection_text"], FLOOD_MESSAGE + ' {"severity":"high"}')
        self.assertEqual(
            view["memory_events"][0]["memory_event_id"], "ME1"
        )
        self.assertEqual(view["memory_events"][0]["event_type"], "inbound_message")
        self.assertEqual(view["memory_events"][0]["authority"], "reported")


class OutboundAndSelfDecisionTests(unittest.TestCase):
    def test_failed_delivery_keeps_failure_and_neutral_recipient(self) -> None:
        memory = Memory(element_id=24, profile={}, tokens_limit=10_000, summarize=False)
        memory.append_outbound_delivery(
            target_id=7,
            content=[{"message": "Please arrange assistance."}],
            delivered=False,
            reason="receiver_not_found",
            decision_context_id="ctx_dp3_tick1_" + "a" * 32,
            source_task_id="T1",
            tool_task_id="TP1",
            decision_point=3,
            tick=1,
        )
        view = memory.freeze_view(decision_point=4, tick=1)
        prompt = view["entries"][0]["prompt_text"]
        self.assertEqual(
            prompt,
            "[M1] Your outbound message to element id: 7 at DP3/T1.\n"
            "Delivery: failed. Reason: \"receiver_not_found\".\n"
            "Content: {\"message\":\"Please arrange assistance.\"}",
        )
        # The Generator recipient is never called an Agent.
        self.assertNotIn("Agent", prompt)
        semantic = memory._semantic_memory_unit(memory._units_for_cut(1)[0])
        self.assertIn("Delivery: failed", semantic["text"])
        self.assertIn("receiver_not_found", semantic["text"])
        self.assertNotIn("Agent", semantic["text"])

    def test_self_decisions_expand_per_answer_with_task_and_answer(self) -> None:
        memory = Memory(element_id=24, profile={}, tokens_limit=10_000, summarize=False)
        memory.append_self_decision(
            answers=[
                _answer("T1", 1, raw="I will use the southern crossing."),
                _answer(
                    "T2",
                    2,
                    raw="I will warn the northern bridge residents.",
                    assignment="Warn the neighbours.",
                ),
            ],
            basis={"task_count": 2},
            decision_context_id="ctx_dp3_tick1_" + "b" * 32,
            decision_point=3,
            tick=1,
        )
        view = memory.freeze_view(decision_point=4, tick=1)
        self.assertEqual(
            view["entries"][0]["prompt_text"],
            "[M1] Your previous decision at DP3/T1.\n"
            "Task: \"Choose a route.\"\n"
            "Decision: \"I will use the southern crossing.\"",
        )
        self.assertEqual(
            view["entries"][1]["prompt_text"],
            "[M2] Your previous decision at DP3/T1.\n"
            "Task: \"Warn the neighbours.\"\n"
            "Decision: \"I will warn the northern bridge residents.\"",
        )
        self.assertEqual(view["entries"][0]["source_task_id"], "T1")
        self.assertEqual(view["entries"][1]["source_task_id"], "T2")
        # The Reflection projection keeps the legacy one-line form.
        self.assertEqual(
            view["entries"][0]["reflection_text"],
            "Task: Choose a route. Decision: I will use the southern crossing.",
        )


class AgentLandingTests(unittest.TestCase):
    def _receiver(self, registry: dict) -> Agent:
        agent = Agent(id=24, agent_type="responder", profile={"role": "responder"})
        agent.ABM_snapshot = {"decision_point": 3, "tick": 1}
        agent.latest_elements_from_ABM = registry
        return agent

    def test_registry_agent_sender_resolves_role_and_ignores_payload_type(self) -> None:
        class FakeCitizen:
            element_type = "Agent"
            agent_type = "citizen"
            narrative = "A resident near the northern bridge."

        agent = self._receiver({12: FakeCitizen()})
        landed = agent.content_landing(
            DockingProtocol(
                sender_id=12,
                receiver_id=24,
                element_type="MALICIOUS-TOOL-TYPE",
                content=[{"message": FLOOD_MESSAGE, "severity": "high"}],
                narrative="Flood warning",
            )
        )
        event = landed["memory_event"]
        self.assertEqual(
            event["source"],
            {"element_id": 12, "element_type": "Agent", "agent_type": "citizen"},
        )
        view = agent.memory_obj.freeze_view(decision_point=4, tick=1)
        prompt = view["entries"][0]["prompt_text"]
        self.assertIn('Received from "citizen" (agent id: 12) at DP3/T1', prompt)
        # The sender's public narrative never enters the received entry.
        self.assertNotIn("northern bridge", prompt)
        self.assertIn("Flood warning", prompt)

    def test_registry_generator_sender_resolves_generator_kind(self) -> None:
        class FakeGenerator:
            element_type = "Generator"
            narrative = "A public clinic bulletin board."

        agent = self._receiver({7: FakeGenerator()})
        landed = agent.content_landing(
            {
                "sender_id": 7,
                "receiver_id": 24,
                "element_type": "tool",
                "narrative": "Clinic bulletin",
                "content": [{"message": "The clinic has reached capacity."}],
                "message_id": "g-1",
            }
        )
        self.assertEqual(
            landed["memory_event"]["source"],
            {"element_id": 7, "element_type": "Generator"},
        )
        view = agent.memory_obj.freeze_view(decision_point=4, tick=1)
        self.assertIn(
            'Received from "Generator" (generator id: 7)',
            view["entries"][0]["prompt_text"],
        )

    def test_typed_lookup_does_not_coerce_ids(self) -> None:
        class FakeCitizen:
            element_type = "Agent"
            agent_type = "citizen"

        agent = self._receiver({12: FakeCitizen()})
        landed = agent.content_landing(
            {
                "sender_id": "12",  # string id must not resolve the int 12 object
                "receiver_id": 24,
                "element_type": "Agent",
                "narrative": "Radio check",
                "content": ["ok"],
                "message_id": "r-1",
            }
        )
        self.assertEqual(
            landed["memory_event"]["source"],
            {"element_id": "12", "element_type": "unknown"},
        )
        view = agent.memory_obj.freeze_view(decision_point=4, tick=1)
        self.assertIn('(element id: "12")', view["entries"][0]["prompt_text"])

    def test_registry_miss_uses_explicit_sender_metadata_only(self) -> None:
        agent = self._receiver({})
        landed = agent.content_landing(
            {
                "sender_id": 31,
                "receiver_id": 24,
                "sender_element_type": "Agent",
                "sender_agent_type": " medic ",
                "element_type": "SNEAKY-TOOL-TYPE",
                "narrative": "Casualty report",
                "content": [{"message": "Send help to the market."}],
                "message_id": "m-1",
            }
        )
        self.assertEqual(
            landed["memory_event"]["source"],
            {"element_id": 31, "element_type": "Agent", "agent_type": "medic"},
        )

        # Explicit role with no explicit kind still identifies an Agent.
        role_only = agent.content_landing(
            {
                "sender_id": "radio-9",
                "receiver_id": 24,
                "sender_agent_type": "dispatcher",
                "narrative": "Blast",
                "content": ["x"],
                "message_id": "m-2",
            }
        )
        self.assertEqual(
            role_only["memory_event"]["source"],
            {"element_id": "radio-9", "element_type": "Agent", "agent_type": "dispatcher"},
        )

        # A plain miss without metadata stays unknown; the payload's tool
        # type is never used as sender identity.
        plain = agent.content_landing(
            {
                "sender_id": "legacy-sender",
                "receiver_id": 24,
                "element_type": "Outcome",
                "narrative": "outcome_injection",
                "content": [{"message": "ordinary payload"}],
            }
        )
        self.assertEqual(
            plain["memory_event"]["source"]["element_type"],
            "unknown",
        )

    def test_registry_changes_after_landing_do_not_rewrite_history(self) -> None:
        class FakeCitizen:
            element_type = "Agent"
            agent_type = "citizen"

        agent = self._receiver({12: FakeCitizen()})
        agent.content_landing(
            {
                "sender_id": 12,
                "receiver_id": 24,
                "narrative": "Flood warning",
                "content": [{"message": FLOOD_MESSAGE}],
                "message_id": "h-1",
            }
        )
        before = agent.memory_obj.freeze_view(decision_point=4, tick=1)
        agent.latest_elements_from_ABM = {}
        after = agent.memory_obj.freeze_view(decision_point=4, tick=1)
        self.assertEqual(
            after["entries"][0]["prompt_text"],
            before["entries"][0]["prompt_text"],
        )
        self.assertIn('Received from "citizen" (agent id: 12)', after["entries"][0]["prompt_text"])

    def test_content_landing_return_structure(self) -> None:
        agent = self._receiver({})
        landed = agent.content_landing(
            {
                "sender_id": 5,
                "receiver_id": 24,
                "sender_element_type": "Agent",
                "sender_agent_type": "citizen",
                "narrative": "n",
                "content": ["c"],
                "message_id": "s-1",
            }
        )
        self.assertIn("memory_event", landed)
        self.assertIn("append_result", landed)
        self.assertEqual(landed["memory_count"], 1)
        self.assertEqual(landed["summaries_count"], 0)
        self.assertTrue(landed["append_result"]["appended"])


class _CapturingSummarizer:
    """Offline stub that records the exact worker input it receives."""

    def __init__(self) -> None:
        self.captured: list[dict] = []

    def __call__(self, payload: dict) -> dict:
        self.captured.append(json.loads(json.dumps(payload)))
        points = []
        for point in payload["decision_points"]:
            content = {category: [] for category in SUMMARY_CATEGORIES}
            for unit in point["memory_units"]:
                event_type = unit["event_type"]
                if event_type in {"inbound_message", "historical_messages_received"}:
                    content["messages_received"].append(self._rewrite_inbound(unit["text"]))
                elif event_type in {"self_decision", "historical_tasks_and_decisions"}:
                    tail = unit["text"].rsplit("Decision: ", 1)[-1].strip('"')
                    content["tasks_and_decisions"].append(f"You decided {tail}")
                elif event_type in {"outbound_delivery", "historical_delivery_outcomes"}:
                    content["delivery_outcomes"].append(
                        unit["text"].split("Content: ", 1)[0].strip()
                    )
            points.append(
                {
                    "decision_point": point["decision_point"],
                    "final_ABM_snapshot": point["final_ABM_snapshot"],
                    "summary_content": content,
                }
            )
        return {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "memory_summary": {"range": payload["range"], "decision_points": points},
        }

    @staticmethod
    def _rewrite_inbound(text: str) -> str:
        # Compact the content but keep speaker identity, reported message, and
        # docking narrative verbatim; already-compacted history passes through.
        header = re.search(r'Received from "([^"]+)" \(\w+ id: (.+?)\)', text)
        if header is None:
            return text
        message = re.search(r'"message":"([^"]*)"', text)
        narrative = re.search(r'Narrative: "([^"]*)"', text)
        item = f"{header.group(1)} {header.group(2)} reported: "
        item += message.group(1) if message else text.split("Content: ", 1)[-1]
        if narrative and narrative.group(1):
            item += f". (docking narrative: {narrative.group(1)})"
        return item


class SummaryAttributionTests(unittest.TestCase):
    def test_compaction_feeds_attributed_units_to_summary_worker(self) -> None:
        summarizer = _CapturingSummarizer()
        memory = Memory(
            element_id=24,
            profile={"role": "resident"},
            tokens_limit=70,
            summarize=True,
            summarizer=summarizer,
        )
        memory.append_inbound(
            source_id=12,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Flood warning",
            content=[{"message": FLOOD_MESSAGE, "severity": "high"}],
            decision_point=1,
            tick=1,
        )
        memory.append_outbound_delivery(
            target_id=7,
            content=[{"message": "Please arrange assistance at the southern crossing."}],
            delivered=False,
            reason="receiver_not_found",
            decision_context_id="ctx_dp1_tick1_" + "a" * 32,
            source_task_id="T1",
            tool_task_id="TP1",
            decision_point=1,
            tick=1,
        )
        result = memory.finalize_decision_point(decision_point=1, final_abm_snapshot=None)
        self.assertTrue(result["summary_registered"], memory.last_summary_error)
        self.assertTrue(summarizer.captured)

        units = [
            unit
            for point in summarizer.captured[0]["decision_points"]
            for unit in point["memory_units"]
        ]
        inbound = next(u for u in units if u["event_type"] == "inbound_message")
        self.assertIn('Received from "citizen" (agent id: 12) at DP1/T1', inbound["text"])
        self.assertIn('Narrative: "Flood warning"', inbound["text"])
        self.assertIn(FLOOD_MESSAGE, inbound["text"])
        # Quoted strings survive intact end-to-end in the captured input.
        self.assertIn('\\"citizen\\"', json.dumps(summarizer.captured[0]))

        # The registered summary keeps attribution inside the frozen view.
        view = memory.freeze_view(decision_point=2, tick=1)
        summary_entry = view["entries"][0]
        self.assertEqual(summary_entry["event_type"], "historical_summary")
        self.assertEqual(summary_entry["authority"], "memory_summary")
        self.assertIn("citizen 12 reported", summary_entry["reflection_text"])
        self.assertIn("My street is flooded", summary_entry["reflection_text"])
        self.assertIn("Flood warning", summary_entry["reflection_text"])
        self.assertIn("receiver_not_found", summary_entry["reflection_text"])

    def test_resummary_input_retains_speaker_subject_and_narrative(self) -> None:
        summarizer = _CapturingSummarizer()
        memory = Memory(
            element_id=24,
            profile={},
            tokens_limit=40,
            summarize=True,
            summarizer=summarizer,
        )
        memory.append_inbound(
            source_id=12,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Flood warning",
            content=[
                {
                    "message": "My street is flooded and the water is still "
                    "rising. I cannot reach the clinic or the pharmacy.",
                    "severity": "high",
                }
            ],
            decision_point=1,
            tick=1,
        )
        memory.finalize_decision_point(decision_point=1, final_abm_snapshot=None)
        memory.append_inbound(
            source_id=13,
            source_type="Agent",
            source_agent_type="citizen",
            narrative="Stranded neighbour",
            content=[
                {
                    "message": "Citizen 13 is stranded near the bridge; "
                    "my street is not flooded."
                }
            ],
            decision_point=2,
            tick=1,
        )
        memory.finalize_decision_point(decision_point=2, final_abm_snapshot=None)
        self.assertGreaterEqual(len(summarizer.captured), 2)

        # Re-summarizing across both DPs must carry the earlier summaries'
        # attributed wording forward as historical units.
        resummary_input = memory._summary_payload_v2(1, 2)
        historical = [
            unit
            for point in resummary_input["decision_points"]
            for unit in point["memory_units"]
            if unit["event_type"] == "historical_messages_received"
        ]
        self.assertTrue(historical)
        joined = " ".join(unit["text"] for unit in historical)
        # Speaker identity, docking narrative, and described subject persist,
        # including the distinction between speaker and subject.
        self.assertIn("citizen 12 reported", joined)
        self.assertIn("Flood warning", joined)
        self.assertIn("citizen 13 reported", joined)
        self.assertIn("Citizen 13 is stranded", joined)
        self.assertIn("not flooded", joined)  # negation is retained

        # The reasoning projection stays valid with summaries present.
        view = memory.freeze_view(decision_point=3, tick=1)
        context = {
            "previous_decision_points": view["previous_decision_points"],
            "additional_context": view["additional_context"],
            "current_active_decision_point": {
                "decision_point": 3,
                "tick": 1,
                "ABM_snapshot": None,
                "network_snapshot": None,
                "surroundings": [],
                "prior_memory_entries": view["current_prior_memory_entries"],
                "task_progress": {"completed_tasks": [], "active_task_id": None},
            },
        }
        normalized = validate_reasoning_memory_context(context)
        self.assertEqual(len(normalized["previous_decision_points"]), 2)


if __name__ == "__main__":
    unittest.main()
