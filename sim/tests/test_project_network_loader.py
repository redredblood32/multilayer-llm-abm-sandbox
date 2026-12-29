from __future__ import annotations

import unittest

from simulation_engine.interface_designs.project_network_loader import (
    LOADED_PROJECT_NETWORK_STATE_KEY,
    replace_project_network_session,
)


class ProjectNetworkLoaderTests(unittest.TestCase):
    def test_success_replaces_topology_and_clears_stale_runtime_state(self) -> None:
        old_layers = [object()]
        state = {
            "layer_": old_layers,
            "agent_descriptors": {"old-agent": {"id": "old-agent"}},
            "generator_descriptors": {"old-generator": {"id": "old-generator"}},
            "element_import_context": {"old-agent": {"source": "old"}},
            "active_layer_idx": 4,
            "flow_state": "old-flow",
            "is_network_locked": False,
            "signaling_payload_batch": [{"old": True}],
            "active_run_id": "old-run",
            "simulation_last_run_report": {"old": True},
            "interface_plotly_topology_state": {"old": True},
            "interface_plotly_topology_hide_clusters_1": ["old-cluster"],
            "topology_plotly_editor_selected_element": "old-agent",
            "topology_plotly_editor_hide_clusters_1": ["old-cluster"],
            "abm_spawn_design_locked": True,
            "abm_spawn_initial_positions": {"old-agent": [1, 1]},
            "element_settings_card_state_registry": {
                "old-agent": {"dirty": True}
            },
            "element_settings_view_choice_old-agent": "Contract Editor",
            "preview_element_hierarchy_expanded": {"layer-id:1", "cluster:cluster-1"},
            "unrelated_provider_configuration": {"keep": True},
        }
        new_layers = [object(), object()]

        def resolver(payload, existing_layers):
            self.assertEqual(payload["meta"]["kind"], "unified_network")
            self.assertEqual(existing_layers, [])
            self.assertEqual(state["agent_descriptors"], {})
            state["agent_descriptors"]["new-agent"] = {"id": "new-agent"}
            state["element_import_context"]["new-agent"] = {"source": "project"}
            return {
                "running_layers": new_layers,
                "isolated_count": 1,
                "cross_count": 1,
                "total_nodes": 2,
                "total_edges": 1,
            }

        def mount_first_layer(layer):
            self.assertIs(layer, new_layers[0])
            state["flow_state"] = "new-flow"

        result = replace_project_network_session(
            state,
            payload={"meta": {"kind": "unified_network"}},
            source_metadata={"project_id": "2", "revision": 4},
            resolver=resolver,
            mount_first_layer=mount_first_layer,
            manual_layout_factory=lambda: "manual-layout",
            new_run_id=lambda: "new-run",
        )

        self.assertIs(state["layer_"], new_layers)
        self.assertEqual(
            state["agent_descriptors"],
            {"new-agent": {"id": "new-agent"}},
        )
        self.assertEqual(state["generator_descriptors"], {})
        self.assertEqual(state["active_layer_idx"], 0)
        self.assertEqual(state["flow_state"], "new-flow")
        self.assertEqual(state["signaling_payload_batch"], [])
        self.assertEqual(state["active_run_id"], "new-run")
        self.assertIsNone(state["simulation_last_run_report"])
        self.assertNotIn("interface_plotly_topology_state", state)
        self.assertNotIn(
            "interface_plotly_topology_hide_clusters_1",
            state,
        )
        self.assertNotIn("topology_plotly_editor_selected_element", state)
        self.assertNotIn(
            "topology_plotly_editor_hide_clusters_1",
            state,
        )
        self.assertNotIn("abm_spawn_design_locked", state)
        self.assertNotIn("abm_spawn_initial_positions", state)
        self.assertNotIn("element_settings_card_state_registry", state)
        self.assertNotIn("element_settings_view_choice_old-agent", state)
        # The imported network starts with every layer heading closed.
        self.assertNotIn("preview_element_hierarchy_expanded", state)
        self.assertEqual(
            state["unrelated_provider_configuration"],
            {"keep": True},
        )
        self.assertEqual(
            state[LOADED_PROJECT_NETWORK_STATE_KEY]["project_id"],
            "2",
        )
        self.assertEqual(result.total_nodes, 2)
        self.assertEqual(result.total_edges, 1)

    def test_resolver_failure_restores_the_complete_previous_session(self) -> None:
        old_layers = [object()]
        old_agents = {"old-agent": {"id": "old-agent"}}
        state = {
            "layer_": old_layers,
            "agent_descriptors": old_agents,
            "generator_descriptors": {},
            "element_import_context": {"old-agent": {"source": "old"}},
            "flow_state": "old-flow",
            "active_run_id": "old-run",
            "interface_plotly_topology_state": {"old": True},
            "abm_spawn_design_locked": True,
            "abm_spawn_initial_positions": {"old-agent": [1, 1]},
            "preview_element_hierarchy_expanded": {"layer-id:1", "cluster:cluster-1"},
            LOADED_PROJECT_NETWORK_STATE_KEY: {"project_id": "1"},
        }

        def failing_resolver(payload, existing_layers):
            state["agent_descriptors"]["partial-agent"] = {}
            state["topology_plotly_editor_notice"] = "partial"
            raise ValueError("broken cross-layer")

        with self.assertRaisesRegex(ValueError, "broken cross-layer"):
            replace_project_network_session(
                state,
                payload={"meta": {"kind": "unified_network"}},
                source_metadata={"project_id": "2"},
                resolver=failing_resolver,
                mount_first_layer=lambda layer: None,
                manual_layout_factory=lambda: "manual",
                new_run_id=lambda: "new-run",
            )

        self.assertIs(state["layer_"], old_layers)
        self.assertIs(state["agent_descriptors"], old_agents)
        self.assertEqual(
            state["agent_descriptors"],
            {"old-agent": {"id": "old-agent"}},
        )
        self.assertEqual(state["flow_state"], "old-flow")
        self.assertEqual(state["active_run_id"], "old-run")
        self.assertEqual(
            state["interface_plotly_topology_state"],
            {"old": True},
        )
        self.assertNotIn("topology_plotly_editor_notice", state)
        self.assertTrue(state["abm_spawn_design_locked"])
        self.assertEqual(
            state["abm_spawn_initial_positions"],
            {"old-agent": [1, 1]},
        )
        # A failed import leaves the previously open branches in place.
        self.assertEqual(
            state["preview_element_hierarchy_expanded"],
            {"layer-id:1", "cluster:cluster-1"},
        )
        self.assertEqual(
            state[LOADED_PROJECT_NETWORK_STATE_KEY],
            {"project_id": "1"},
        )


    def test_import_into_a_workspace_without_a_run_id_clears_branches(self) -> None:
        """The importer clears branch keys when there is no prior run ID."""
        state = {
            "layer_": [object()],
            "agent_descriptors": {},
            "generator_descriptors": {},
            "preview_element_hierarchy_expanded": {"layer-id:1"},
        }
        # No active_run_id: the draft-generation cleanup would ignore the
        # first run id, so the import itself must close the tree.
        self.assertNotIn("active_run_id", state)

        replace_project_network_session(
            state,
            payload={"meta": {"kind": "unified_network"}},
            source_metadata={"project_id": "2"},
            resolver=lambda _payload, _layers: {
                "running_layers": [object()], "total_nodes": 1,
            },
            mount_first_layer=lambda _layer: None,
            manual_layout_factory=lambda: object(),
            new_run_id=lambda: "first-run",
        )
        self.assertNotIn("preview_element_hierarchy_expanded", state)


class FinalizedNetworkRollbackTests(unittest.TestCase):
    def test_finalizer_and_receipt_conversion_failures_restore_only_changed_keys(self):
        for fail_at in ("finalizer", "receipt"):
            with self.subTest(fail_at=fail_at):
                class MountedState(dict):
                    def __setitem__(self, key, value):
                        if key == "project_network_selector":
                            raise AssertionError("unchanged mounted selector was reassigned")
                        return super().__setitem__(key, value)
                state = MountedState(
                    project_network_selector="1", layer_=[object()],
                    element_settings_save_receipts={"old": {"stamp": "keep"}},
                    active_run_id="old-run",
                )
                before = dict(state)
                def finalize():
                    state["element_settings_save_receipts"] = {"candidate": {"stamp": "new"}}
                    state["new_derived_key"] = "candidate"
                    if fail_at == "finalizer":
                        raise ValueError("injected finalizer error")
                def resolver(_payload, _layers):
                    return {"running_layers": [object()], "total_nodes": "invalid" if fail_at == "receipt" else 1}
                with self.assertRaises(ValueError):
                    replace_project_network_session(
                        state, payload={}, source_metadata={}, resolver=resolver,
                        mount_first_layer=lambda _layer: None,
                        manual_layout_factory=lambda: object(), new_run_id=lambda: "new-run",
                        finalize=finalize,
                    )
                self.assertEqual(dict(state), before)


if __name__ == "__main__":
    unittest.main()
