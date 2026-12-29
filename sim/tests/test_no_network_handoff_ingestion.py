"""Ingestion contract test for Network Builder 'no network' handoff payloads.

A no-network layer exports the standard unified handoff JSON with every agent
as a standalone node and an empty edge list. The simulation engine must accept
it unchanged (agents get empty ego network snapshots at runtime, per NET-05).
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


def _load_interface():
    spec = importlib.util.spec_from_file_location(
        "sim_iface_no_network_test", _INTERFACE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _no_network_unified_payload() -> dict:
    """Mirror the presim handoff_export output for a no-network layer."""
    return {
        "meta": {
            "kind": "unified_network",
            "source_system": "network_engine_reimagined",
            "schema_version": "simulation_network_handoff.v2",
        },
        "isolated_layers": [
            {
                "meta": {
                    "kind": "isolated_layer_network",
                    "layer_key": "Researchers",
                    "layer_label": "Layer Researchers",
                    "source_system": "network_engine_reimagined",
                },
                "network": {
                    "clusters": [],
                    "standalone_nodes": [
                        {
                            "element_id": "agent-1",
                            "element_type": "agent",
                            "agent_type": "Researchers",
                            "label": "Researchers:1",
                            "profile": {"region": "North"},
                            "pathways": None,
                            "x": 0,
                            "y": 0,
                        },
                        {
                            "element_id": "agent-2",
                            "element_type": "agent",
                            "agent_type": "Researchers",
                            "label": "Researchers:2",
                            "profile": {"region": "South"},
                            "pathways": None,
                            "x": 700,
                            "y": 400,
                        },
                    ],
                    "edges": [],
                },
            }
        ],
        "cross_layers": [],
    }


class NoNetworkHandoffIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.iface = _load_interface()

    def test_unified_resolver_accepts_no_network_layer(self) -> None:
        summary = self.iface.resolve_unified_network_json(
            _no_network_unified_payload(), []
        )
        self.assertEqual(summary["isolated_count"], 1)
        imported = summary["running_layers"][0]
        agent_nodes = [
            node for node in imported.nodes if str(node.id).startswith("agent-")
        ]
        self.assertEqual(len(agent_nodes), 2)
        # No agent-to-agent edges: every imported edge is a visual spoke from
        # the cluster-import hub the UI adds for standalone nodes.
        agent_edge_count = sum(
            1
            for edge in imported.edges
            if str(edge.source).startswith("agent-")
            and str(edge.target).startswith("agent-")
        )
        self.assertEqual(agent_edge_count, 0)

    def test_session_replacement_commits_no_network_layer(self) -> None:
        from simulation_engine.interface_designs.project_network_loader import (
            replace_project_network_session,
        )

        session_state: dict = {"layer_": [], "active_layer_idx": 0}
        result = replace_project_network_session(
            session_state,
            payload=_no_network_unified_payload(),
            source_metadata={"source": "test"},
            resolver=self.iface.resolve_unified_network_json,
            mount_first_layer=lambda layer: None,
            manual_layout_factory=lambda: {},
            new_run_id=lambda: "run-no-network-test",
        )
        self.assertEqual(result.isolated_count, 1)
        self.assertEqual(len(session_state["layer_"]), 1)


if __name__ == "__main__":
    unittest.main()
