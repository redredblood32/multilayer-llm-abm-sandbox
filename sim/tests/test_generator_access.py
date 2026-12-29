from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
from simulation_engine.runtime.prompt_snapshot_projection import (
    PromptSnapshotProjectionError,
    validate_abm_prompt_snapshot,
)
from simulation_engine.sub_agents.agent_responder import normalize_surroundings
from simulation_engine.sub_agents.generator_main import Generator


def _no_action_llm(_payload):
    return {
        "decision": {
            "status": "no_action",
            "objective": None,
            "reason": "No outbound work is required.",
        }
    }


def _processor() -> runtime.processor:
    return runtime.processor(
        step_0_plan={
            "elements": [],
            "abm": {},
            "network": {},
            "run_config": {
                "run_id": "generator-access-test",
                "decision_points": 1,
                "ticks_per_decision_point": 1,
                "reflection_ingestion": {"enabled": False},
            },
        },
        llm=_no_action_llm,
    )


class GeneratorAccessTests(unittest.TestCase):
    def setUp(self):
        self.agent_a = SimpleNamespace(
            id="agent-a",
            element_type="Agent",
            element_active=True,
            narrative="Agent A",
        )
        self.agent_b = SimpleNamespace(
            id="agent-b",
            element_type="Agent",
            element_active=True,
            narrative="Agent B",
        )
        self.generator = Generator(
            "generator-1",
            llm=_no_action_llm,
            abm_snapshot_access="local",
        )
        self.generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}
        self.abm = runtime.ABM(
            grid_size=4,
            subgrid_size=2,
            cell_capacity=2,
            seed=1,
        )
        self.abm.load_elements(
            [self.agent_a, self.agent_b, self.generator]
        )
        self.abm.agent_positions = {
            "agent-a": (0, 0),
            "agent-b": (0, 3),
        }
        self.abm.cell_occupancy[(0, 0)].append("agent-a")
        self.abm.cell_occupancy[(0, 3)].append("agent-b")

    def test_runtime_local_context_uses_authoritative_pending_senders(self):
        for mutation in ("nested", "clear", "replace"):
            with self.subTest(mutation=mutation):
                generator = Generator("generator-1")
                generator.content_landing({"sender_id": "agent-a", "content": ["first"]})
                generator.content_landing({"sender_id": "agent-a", "content": ["second"]})
                generator.content_landing({"sender_id": "agent-b", "content": ["third"]})
                if mutation == "nested":
                    generator.json_task["memory"][0]["sender_id"] = "injected"
                elif mutation == "clear":
                    generator.json_task["memory"].clear()
                else:
                    generator.json_task["memory"] = [{"sender_id": "injected"}]
                wrapper = self.abm._build_generator_sender_local_payload(generator)
                self.assertEqual([row["sender_id"] for row in wrapper["sender_snapshots"]], ["agent-a", "agent-b"])
                self.assertTrue(all(row["snapshot"] is not None for row in wrapper["sender_snapshots"]))

    def test_local_sender_batch_refreshes_at_each_activation(self):
        processor_obj = _processor()
        processor_obj.elements = {
            "agent-a": self.agent_a,
            "agent-b": self.agent_b,
            "generator-1": self.generator,
        }
        processor_obj.abm = self.abm
        processor_obj.abm_setup = {
            "access_level": {
                "agent-a": {"scope": "none"},
                "agent-b": {"scope": "none"},
                "generator-1": {"scope": "sender_local"},
            }
        }
        processor_obj._configure_abm_access_level()

        self.generator.content_landing(
            {"sender_id": "agent-a", "content": [{"message": "first"}]}
        )
        self.abm.push_ABM_snapshots_to_elements(
            element_ids=["generator-1"],
            decision_point=1,
            tick=0,
        )
        wrapper = self.generator.ABM_snapshot
        self.assertEqual(wrapper["access_scope"], "sender_local_batch")
        self.assertEqual(len(wrapper["sender_snapshots"]), 1)
        self.assertEqual(wrapper["sender_snapshots"][0]["sender_id"], "agent-a")
        self.assertEqual(
            wrapper["sender_snapshots"][0]["snapshot"]["current_subgrid"][
                "subgrid_id"
            ],
            0,
        )
        self.assertNotIn(
            "agent_ids",
            wrapper["sender_snapshots"][0]["snapshot"]["current_subgrid"][
                "attributes"
            ],
        )

        # The Agent moves after the boundary push. Activation must rebuild the
        # sender-local view instead of reusing subgrid 0.
        self.abm.move_agents({"agent-a": (3, 0)}, decision_point=1, tick=1)
        self.generator.dock_and_send()
        self.assertEqual(
            self.generator.ABM_snapshot["sender_snapshots"][0]["snapshot"][
                "current_subgrid"
            ]["subgrid_id"],
            2,
        )

        self.generator.content_landing(
            {"sender_id": "agent-b", "content": [{"message": "second"}]}
        )
        self.generator.dock_and_send()
        self.assertEqual(
            self.generator.ABM_snapshot["sender_snapshots"][0]["snapshot"][
                "current_subgrid"
            ]["subgrid_id"],
            1,
        )

        # The sender Agents themselves have ABM access none, but Generator
        # local access deliberately builds their personal spatial view.
        self.assertEqual(
            processor_obj.abm.access_level["agent-a"],
            {"scope": "none"},
        )

    def test_local_invalid_sender_cases_clear_stale_context(self):
        self.generator.configure_abm_snapshot_access(
            "local",
            self.abm.resolve_generator_snapshot,
        )
        invalid_senders = (None, "missing", "generator-1")
        for sender_id in invalid_senders:
            self.generator.update_ABM_snapshot_to_json_task({"stale": True})
            self.generator.content_landing(
                {"sender_id": sender_id, "content": [{"message": "invalid"}]}
            )
            self.generator.dock_and_send()
            wrapper = self.generator.ABM_snapshot
            self.assertEqual(wrapper["access_scope"], "sender_local_batch")
            self.assertEqual(
                [row["sender_id"] for row in wrapper["sender_snapshots"]],
                [sender_id],
            )
            self.assertIsNone(wrapper["sender_snapshots"][0]["snapshot"])

        self.agent_b.element_active = False
        self.generator.update_ABM_snapshot_to_json_task({"stale": True})
        self.generator.content_landing(
            {"sender_id": "agent-b", "content": [{"message": "inactive"}]}
        )
        self.generator.dock_and_send()
        self.assertIsNone(
            self.generator.ABM_snapshot["sender_snapshots"][0]["snapshot"]
        )

        self.agent_b.element_active = True
        old_position = self.abm.agent_positions.pop("agent-b")
        self.abm.cell_occupancy[old_position].remove("agent-b")
        self.generator.update_ABM_snapshot_to_json_task({"stale": True})
        self.generator.content_landing(
            {"sender_id": "agent-b", "content": [{"message": "unpositioned"}]}
        )
        self.generator.dock_and_send()
        self.assertIsNone(
            self.generator.ABM_snapshot["sender_snapshots"][0]["snapshot"]
        )

    def test_local_snapshot_rows_follow_unique_typed_senders(self):
        peer_generator = Generator("generator-2", llm=_no_action_llm)
        numeric_agent = SimpleNamespace(
            id=12,
            element_type="Agent",
            element_active=True,
            narrative="Agent 12",
        )
        self.abm.load_elements(
            [self.agent_a, self.agent_b, numeric_agent, peer_generator, self.generator]
        )
        self.abm.agent_positions[12] = (1, 1)
        self.abm.cell_occupancy[(1, 1)].append(12)
        self.generator.latest_elements_from_ABM = {
            "agent-a": self.agent_a,
            "agent-b": self.agent_b,
            12: numeric_agent,
            "generator-2": peer_generator,
        }
        self.generator.configure_abm_snapshot_access(
            "local",
            self.abm.resolve_generator_snapshot,
        )

        for payload in (
            {"sender_id": "agent-a", "content": [{"message": "one"}]},
            {"sender_id": "agent-a", "content": [{"message": "repeat"}]},
            {"sender_id": 12, "content": [{"message": "numeric"}]},
            {"sender_id": "12", "content": [{"message": "string id"}]},
            {"sender_id": "generator-2", "content": [{"message": "peer"}]},
        ):
            self.generator.content_landing(payload)

        self.generator.dock_and_send()
        rows = self.generator.ABM_snapshot["sender_snapshots"]
        self.assertEqual(
            [row["sender_id"] for row in rows],
            ["agent-a", 12, "12", "generator-2"],
        )
        self.assertEqual(
            [row["sender_kind"] for row in rows],
            ["agent", "agent", "element", "generator"],
        )
        self.assertIsNotNone(rows[0]["snapshot"])
        self.assertIsNotNone(rows[1]["snapshot"])
        self.assertIsNone(rows[2]["snapshot"])
        self.assertIsNone(rows[3]["snapshot"])

        # An empty claimed inbox resolves to no snapshot at all.
        self.generator.update_ABM_snapshot_to_json_task({"stale": True})
        self.generator.dock_and_send()
        self.assertIsNone(self.generator.ABM_snapshot)

    def test_local_nonempty_batch_preserves_null_rows_without_resolver(self):
        # Local access with no resolver configured: a nonempty claimed batch
        # must still produce the sender-local wrapper with null snapshots.
        numeric_agent = SimpleNamespace(
            id=12,
            element_type="Agent",
            agent_type="citizen",
            element_active=True,
            narrative="Agent 12",
        )
        peer_generator = Generator("generator-2", llm=_no_action_llm)
        self.generator.latest_elements_from_ABM = {
            "agent-a": self.agent_a,
            12: numeric_agent,
            "generator-2": peer_generator,
        }

        for payload in (
            {"sender_id": "agent-a", "content": [{"message": "first"}]},
            {"sender_id": "agent-a", "content": [{"message": "repeat"}]},
            {"sender_id": 12, "content": [{"message": "numeric"}]},
            {"sender_id": "12", "content": [{"message": "string id"}]},
            {"sender_id": "generator-2", "content": [{"message": "peer"}]},
        ):
            self.generator.content_landing(payload)

        self.generator.update_ABM_snapshot_to_json_task({"stale": True})
        self.generator.dock_and_send()

        wrapper = self.generator.ABM_snapshot
        self.assertEqual(wrapper["access_scope"], "sender_local_batch")
        rows = wrapper["sender_snapshots"]
        self.assertEqual(
            [row["sender_id"] for row in rows],
            ["agent-a", 12, "12", "generator-2"],
        )
        self.assertEqual(
            [row["sender_kind"] for row in rows],
            ["agent", "agent", "element", "generator"],
        )
        self.assertTrue(all(row["snapshot"] is None for row in rows))
        self.assertNotIn("stale", json.dumps(wrapper, sort_keys=True))

        # An inactive Generator with the same nonempty batch keeps one null
        # row per unique sender instead of dropping the wrapper.
        self.generator.element_active = False
        self.generator.content_landing(
            {"sender_id": "agent-a", "content": [{"message": "again"}]}
        )
        self.generator.update_ABM_snapshot_to_json_task({"stale": True})
        self.generator.dock_and_send()
        inactive_rows = self.generator.ABM_snapshot["sender_snapshots"]
        self.assertEqual(
            [row["sender_id"] for row in inactive_rows],
            ["agent-a"],
        )
        self.assertIsNone(inactive_rows[0]["snapshot"])

    def test_local_resolver_failure_does_not_suppress_other_senders(self):
        self.generator.latest_elements_from_ABM = {
            "agent-a": self.agent_a,
            "agent-b": self.agent_b,
        }

        def flaky_resolver(generator_id, mode, sender_id):
            if sender_id == "agent-a":
                raise ValueError("resolver blew up")
            return self.abm.resolve_generator_snapshot(
                generator_id,
                mode,
                sender_id,
            )

        self.generator.configure_abm_snapshot_access("local", flaky_resolver)
        self.generator.content_landing(
            {"sender_id": "agent-a", "content": [{"message": "first"}]}
        )
        self.generator.content_landing(
            {"sender_id": "agent-b", "content": [{"message": "second"}]}
        )

        self.generator.dock_and_send()

        rows = self.generator.ABM_snapshot["sender_snapshots"]
        self.assertEqual(
            [row["sender_id"] for row in rows],
            ["agent-a", "agent-b"],
        )
        self.assertIsNone(rows[0]["snapshot"])
        self.assertIsNotNone(rows[1]["snapshot"])
        self.assertEqual(
            rows[1]["snapshot"]["current_subgrid"]["subgrid_id"],
            1,
        )

    def test_all_and_none_are_refreshed_at_activation(self):
        self.agent_b.element_active = False
        self.generator.configure_abm_snapshot_access(
            "all",
            self.abm.resolve_generator_snapshot,
        )
        self.generator.content_landing(
            {"sender_id": "missing", "content": [{"message": "all"}]}
        )
        self.generator.dock_and_send()
        self.assertEqual(
            self.generator.ABM_snapshot,
            {
                "access_scope": "full",
                "subgrids": [
                    {
                        "subgrid_id": 0,
                        "attributes": {
                            "subgrid_colour": "white",
                            "agent_ids": ["agent-a"],
                        },
                    },
                    {
                        "subgrid_id": 1,
                        "attributes": {
                            "subgrid_colour": "white",
                            "agent_ids": [],
                        },
                    },
                    {
                        "subgrid_id": 2,
                        "attributes": {
                            "subgrid_colour": "white",
                            "agent_ids": [],
                        },
                    },
                    {
                        "subgrid_id": 3,
                        "attributes": {
                            "subgrid_colour": "white",
                            "agent_ids": [],
                        },
                    },
                ],
            },
        )

        self.generator.update_ABM_snapshot_to_json_task({"stale": True})
        self.generator.configure_abm_snapshot_access(
            "none",
            self.abm.resolve_generator_snapshot,
        )
        self.generator.dock_and_send()
        self.assertIsNone(self.generator.ABM_snapshot)

    def test_agent_full_and_generator_all_share_current_membership(self):
        numeric_agent = SimpleNamespace(
            id=7,
            element_type="Agent",
            element_active=True,
            narrative="Agent 7",
        )
        self.abm.load_elements(
            [self.agent_a, self.agent_b, numeric_agent, self.generator]
        )
        self.abm.agent_positions[7] = (1, 1)
        self.abm.cell_occupancy[(1, 1)].append(7)
        self.agent_b.element_active = False

        self.generator.configure_abm_snapshot_access(
            "all",
            self.abm.resolve_generator_snapshot,
        )
        self.generator.dock_and_send()
        agent_snapshot = self.abm._build_observer_abm_payload(
            "agent-a",
            "full",
        )

        self.assertEqual(self.generator.ABM_snapshot, agent_snapshot)
        self.assertEqual(
            agent_snapshot["subgrids"][0]["attributes"]["agent_ids"],
            [7, "agent-a"],
        )
        self.assertEqual(
            agent_snapshot["subgrids"][1]["attributes"]["agent_ids"],
            [],
        )
        self.assertNotIn("elements", agent_snapshot)

        personal = self.abm._build_observer_abm_payload(
            "agent-a",
            "personal",
        )
        self.assertNotIn(
            "agent_ids",
            personal["current_subgrid"]["attributes"],
        )

        surroundings = normalize_surroundings(
            agent_snapshot,
            {"connected_elements": []},
        )
        self.assertIn(
            'agent_ids is [7, "agent-a"]',
            surroundings[0]["prompt_text"],
        )

    def test_full_membership_tracks_deactivation_and_reactivation(self):
        initial_position = self.abm.agent_positions["agent-b"]

        active_snapshot = self.abm._build_observer_abm_payload(
            "agent-a",
            "full",
        )
        self.assertEqual(
            active_snapshot["subgrids"][1]["attributes"]["agent_ids"],
            ["agent-b"],
        )

        self.abm.set_element_active("agent-b", False)
        inactive_snapshot = self.abm._build_observer_abm_payload(
            "agent-a",
            "full",
        )
        self.assertEqual(
            inactive_snapshot["subgrids"][1]["attributes"]["agent_ids"],
            [],
        )
        self.assertEqual(self.abm.agent_positions["agent-b"], initial_position)
        self.assertIn("agent-b", self.abm.cell_occupancy[initial_position])
        self.assertIn(
            "agent-b",
            self.abm.Grid_level_snapshot["subgrids"][1]["occupants"],
        )

        self.abm.set_element_active("agent-b", True)
        reactivated_snapshot = self.abm._build_observer_abm_payload(
            "agent-a",
            "full",
        )
        self.assertEqual(
            reactivated_snapshot["subgrids"][1]["attributes"]["agent_ids"],
            ["agent-b"],
        )

    def test_inactive_recipient_can_receive_filtered_full_snapshot(self):
        self.agent_b.element_active = False
        self.generator.element_active = False
        self.generator.push_inactive_snapshots = True
        self.abm.access_level["generator-1"] = "full"

        pushed = self.abm.push_ABM_snapshots_to_elements(
            element_ids=["generator-1"],
            decision_point=1,
            tick=0,
        )

        self.assertIn("generator-1", pushed)
        self.assertEqual(
            self.generator.ABM_snapshot["subgrids"][1]["attributes"]["agent_ids"],
            [],
        )
        self.assertIn(
            "agent-b",
            self.abm.Grid_level_snapshot["subgrids"][1]["occupants"],
        )

    def test_full_membership_refreshes_after_agent_movement(self):
        self.generator.configure_abm_snapshot_access(
            "all",
            self.abm.resolve_generator_snapshot,
        )
        self.generator.dock_and_send()
        self.assertEqual(
            self.generator.ABM_snapshot["subgrids"][0]["attributes"]["agent_ids"],
            ["agent-a"],
        )

        self.abm.move_agents({"agent-a": (3, 0)}, decision_point=1, tick=1)
        self.generator.dock_and_send()
        self.assertEqual(
            self.generator.ABM_snapshot["subgrids"][0]["attributes"]["agent_ids"],
            [],
        )
        self.assertEqual(
            self.generator.ABM_snapshot["subgrids"][2]["attributes"]["agent_ids"],
            ["agent-a"],
        )

    def test_agent_ids_is_reserved_and_duplicate_occupancy_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "runtime-owned"):
            self.abm.set_subgrid_feature("agent_ids", ["spoofed"])

        self.abm.cell_occupancy[(0, 0)].append("agent-a")
        with self.assertRaisesRegex(
            PromptSnapshotProjectionError,
            "duplicate agent ids",
        ):
            self.abm._build_observer_abm_payload("agent-a", "full")

    def test_prompt_schema_requires_agent_ids_only_for_full_access(self):
        schema_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "contracts"
            / "prompt_snapshots"
            / "abm_prompt_snapshot.v1.schema.json"
        )
        validator = Draft202012Validator(
            json.loads(schema_path.read_text(encoding="utf-8"))
        )
        validator.validate(
            {
                "access_scope": "full",
                "subgrids": [
                    {
                        "subgrid_id": 0,
                        "attributes": {
                            "subgrid_colour": "white",
                            "agent_ids": [7, "agent-a"],
                        },
                    }
                ],
            }
        )

        missing_membership = {
            "access_scope": "full",
            "subgrids": [
                {
                    "subgrid_id": 0,
                    "attributes": {"subgrid_colour": "white"},
                }
            ],
        }
        self.assertTrue(list(validator.iter_errors(missing_membership)))
        with self.assertRaisesRegex(
            PromptSnapshotProjectionError,
            "must contain agent_ids",
        ):
            validate_abm_prompt_snapshot(missing_membership)

        personal_with_membership = {
            "access_scope": "personal",
            "current_subgrid": {
                "subgrid_id": 0,
                "attributes": {
                    "subgrid_colour": "white",
                    "agent_ids": ["agent-a"],
                },
            },
        }
        self.assertTrue(list(validator.iter_errors(personal_with_membership)))
        with self.assertRaisesRegex(
            PromptSnapshotProjectionError,
            "only available in full",
        ):
            validate_abm_prompt_snapshot(personal_with_membership)

    def test_runtime_network_has_no_access_level_policy(self):
        processor_obj = _processor()
        processor_obj.elements = {
            "agent-a": self.agent_a,
            "generator-1": self.generator,
        }
        processor_obj.network_obj = runtime.network()
        self.assertFalse(hasattr(processor_obj.network_obj, "access_level"))
        self.assertFalse(hasattr(processor_obj, "network_access_level_cfg"))
        self.assertFalse(hasattr(processor_obj, "_configure_network_access_level"))

    def test_processor_initialization_migrates_generator_access(self):
        processor_obj = runtime.processor(
            step_0_plan={
                "elements": [
                    {
                        "id": "generator-legacy",
                        "type": "generator",
                        "element_active": True,
                        "abm_snapshot_access": "personal",
                    }
                ],
                "abm": {
                    "grid_size": 4,
                    "subgrid_size": 2,
                    "cell_capacity": 1,
                    "access_level": {},
                },
                "network": {
                    "signaling_payload_batch": [],
                },
                "run_config": {
                    "run_id": "generator-access-initialization-test",
                    "decision_points": 1,
                    "ticks_per_decision_point": 1,
                    "reflection_ingestion": {"enabled": False},
                },
            },
            llm=_no_action_llm,
        )

        initialization = processor_obj.initialize()
        generator = processor_obj.elements["generator-legacy"]

        self.assertTrue(initialization["initialized"])
        self.assertEqual(generator.abm_snapshot_access, "local")
        self.assertEqual(
            processor_obj.abm.access_level["generator-legacy"],
            {"scope": "sender_local"},
        )
        self.assertEqual(
            generator.network,
            {"connected_elements": []},
        )
        self.assertEqual(
            generator.json_task["network_snapshot"],
            {"connected_elements": []},
        )

    def test_topology_generator_defaults_and_legacy_migration(self):
        state = pte.build_empty_topology_state()
        generator_node = pte.add_node(
            state,
            kind=pte.NODE_GENERATOR,
            layer_id=1,
        )
        descriptor = state.generator_descriptors[generator_node.id]
        self.assertEqual(descriptor["abm_snapshot_access"], "none")
        self.assertNotIn("network_snapshot_access", descriptor)

        pte.save_node_settings(
            state,
            generator_node.id,
            label="Generator",
            settings={
                **descriptor,
                "abm_snapshot_access": "full",
                "network_snapshot_access": "none",
            },
        )
        descriptor = state.generator_descriptors[generator_node.id]
        self.assertEqual(descriptor["abm_snapshot_access"], "all")
        self.assertNotIn("network_snapshot_access", descriptor)

        pte.save_node_settings(
            state,
            generator_node.id,
            label="Generator",
            settings={
                **descriptor,
                "abm_snapshot_access": "personal",
            },
        )
        self.assertEqual(
            state.generator_descriptors[generator_node.id][
                "abm_snapshot_access"
            ],
            "local",
        )

    def test_main_ui_export_has_no_generator_network_access(self):
        source_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        source = source_path.read_text(encoding="utf-8")
        generator_export = source.split(
            "for gen_id, desc in st.session_state.generator_descriptors.items():",
            1,
        )[1].split("\n    abm =", 1)[0]
        self.assertIn('"scope": "sender_local"', generator_export)
        self.assertNotIn("network_snapshot_access", generator_export)
        self.assertNotIn(
            "network_access_level[resolved_generator_id]",
            generator_export,
        )

        generator_panel = source.split(
            "def _render_generator_element_setup_panel(",
            1,
        )[1].split(
            "def _render_cluster_element_setup_panel(",
            1,
        )[0]
        self.assertIn("GENERATOR_ABM_ACCESS_VALUES", generator_panel)
        self.assertNotIn('"Network Snapshot Access"', generator_panel)
        self.assertNotIn("generator_network_snapshot_access", generator_panel)


if __name__ == "__main__":
    unittest.main()
