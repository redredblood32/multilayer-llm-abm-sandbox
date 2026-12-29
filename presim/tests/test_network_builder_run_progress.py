from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.network_builder import interface_network_toolbox as ui
from pre_simulation.shared.run_progress_panel import run_progress_view_html


class _SessionState(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


def _context(*, within_llm: bool = False, between_llm: bool = False):
    return {
        "agent_count": 12,
        "type_names": ["Researchers", "Policymakers"],
        "type_count": 2,
        "orders": [
            {
                "order_id": "research_to_policy",
                "bottom_layer_id": "Researchers",
                "top_layer_id": "Policymakers",
                "index": 1,
            }
        ],
        "order_count": 1,
        "within_llm_required": within_llm,
        "within_llm_scope_count": 1 if within_llm else 0,
        "between_llm_required": between_llm,
        "between_llm_scope_count": 1 if between_llm else 0,
    }


class NetworkRunProgressReducerTests(unittest.TestCase):
    def test_engine_emits_the_four_explicit_ui_phases(self) -> None:
        state = _SessionState(
            network_csv_validation={
                "valid": True,
                "dataframe": pd.DataFrame(
                    [
                        {"agent_id": 1, "agent_type": "A", "type": "A", "profile": "one"},
                        {"agent_id": 2, "agent_type": "A", "type": "A", "profile": "two"},
                    ]
                ),
            },
            network_movement_config={
                "grid_size": 2,
                "subgrid_size": 2,
                "max_steps": 0,
                "seed": 1,
                "movement_assignments": {
                    "A": {"module_id": "random_walk", "params": {}}
                },
                "logic_assignments": {
                    "A": {
                        "enabled_modules": [
                            {"module_id": "density", "params": {"ideal_density": 0.3}}
                        ],
                        "operators": [],
                    }
                },
            },
            network_inter_layer_orders_config={"orders": []},
            network_contract_assignments={"A": {"name": "no_llm"}},
            network_run_status="idle",
        )
        phases = []
        with mock.patch.object(ui.st, "session_state", state):
            payload = ui._run_network_engine_from_locked_state(
                progress_callback=lambda index, total, label: phases.append(
                    (index, total, label)
                )
            )

        self.assertEqual(
            phases,
            [
                (1, 4, "Load agent population"),
                (2, 4, "Apply network settings"),
                (3, 4, "Isolated layer execution"),
                (4, 4, "Build result package"),
            ],
        )
        self.assertIn("result", payload)
        self.assertIn("metadata", payload)

    def test_preparation_and_no_llm_within_type_flow(self) -> None:
        context = _context()
        snapshot = ui._initial_network_progress_snapshot(context)
        self.assertEqual(snapshot["major_key"], "preparing")
        self.assertEqual(snapshot["active_minor_key"], "preparing.load")
        self.assertEqual(snapshot["detail"], "12 agents · 2 agent types")

        snapshot = ui._network_progress_after_phase(
            snapshot, context, "Apply network settings"
        )
        self.assertEqual(snapshot["active_minor_key"], "preparing.settings")
        self.assertEqual(snapshot["completed_minor_keys"], ["preparing.load"])

        snapshot = ui._network_progress_after_phase(
            snapshot, context, "Isolated layer execution"
        )
        self.assertEqual(snapshot["major_key"], "within")
        self.assertEqual(snapshot["active_minor_key"], "within.collect")
        self.assertNotIn(
            "within.evaluate",
            [step.key for step in ui._network_progress_steps("within", context)],
        )

        snapshot = ui._network_progress_after_movement_event(
            snapshot,
            context,
            {
                "kind": "step_completed",
                "active_layer_id": "Policymakers",
                "active_layer_index": 2,
                "active_layer_total": 2,
                "step_index": 18,
                "met_pair_count": 42,
            },
        )
        self.assertEqual(
            snapshot["detail"],
            "Type 2/2: Policymakers · Step 18 · 42 encounters",
        )

        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {
                "kind": "layer_movement_prepared",
                "layer_index": 2,
                "layer_total": 2,
            },
        )
        self.assertEqual(snapshot["active_minor_key"], "within.create")
        self.assertEqual(snapshot["completed_minor_keys"], ["within.collect"])

        snapshot = ui._network_progress_after_sequence_event(
            snapshot, context, {"kind": "result_assembly_completed"}
        )
        self.assertIsNone(snapshot["active_minor_key"])
        self.assertEqual(
            snapshot["completed_minor_keys"],
            ["within.collect", "within.create"],
        )

        unchanged = ui._network_progress_after_movement_event(
            snapshot,
            context,
            {"kind": "step_started", "step_index": 1},
        )
        self.assertEqual(unchanged, snapshot)

    def test_llm_flow_is_monotonic_across_repeated_events(self) -> None:
        context = _context(within_llm=True)
        snapshot = ui._network_progress_after_phase(
            ui._initial_network_progress_snapshot(context),
            context,
            "Isolated layer execution",
        )
        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {
                "kind": "layer_movement_prepared",
                "layer_index": 2,
                "layer_total": 2,
            },
        )
        self.assertEqual(snapshot["active_minor_key"], "within.evaluate")

        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {"kind": "isolated_llm_pool_started", "llm_request_count": 7},
        )
        self.assertEqual(snapshot["detail"], "Checking 7 connection groups")
        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {"kind": "isolated_llm_pool_completed"},
        )
        self.assertEqual(snapshot["active_minor_key"], "within.create")
        self.assertEqual(
            snapshot["completed_minor_keys"],
            ["within.collect", "within.evaluate"],
        )

        repeated_old_event = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {"kind": "homophily_started", "llm_request_count": 7},
        )
        self.assertEqual(repeated_old_event, snapshot)

    def test_between_type_flow_and_conditional_evaluation(self) -> None:
        context = _context(between_llm=True)
        within_complete = {
            "major_key": "within",
            "active_minor_key": None,
            "completed_minor_keys": ["within.collect", "within.create"],
            "detail": "",
            "state": "running",
        }
        snapshot = ui._network_progress_after_sequence_event(
            within_complete, context, {"kind": "inter_layer_started"}
        )
        self.assertEqual(snapshot["major_key"], "between")
        self.assertEqual(snapshot["active_minor_key"], "between.collect")

        snapshot = ui._network_progress_after_movement_event(
            snapshot,
            context,
            {
                "kind": "step_completed",
                "order_id": "research_to_policy",
                "step_index": 9,
                "met_pair_count": 21,
            },
        )
        self.assertEqual(
            snapshot["detail"],
            "Connection 1/1: Researchers → Policymakers · Step 9 · 21 encounters",
        )
        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {
                "kind": "inter_layer_order_movement_prepared",
                "order_id": "research_to_policy",
                "order_index": 1,
                "order_total": 1,
            },
        )
        self.assertEqual(snapshot["active_minor_key"], "between.evaluate")
        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {"kind": "inter_layer_llm_pool_completed"},
        )
        self.assertEqual(snapshot["active_minor_key"], "between.create")
        snapshot = ui._network_progress_after_sequence_event(
            snapshot,
            context,
            {"kind": "inter_layer_completed", "connection_edge_count": 5},
        )
        self.assertIsNone(snapshot["active_minor_key"])
        self.assertEqual(
            snapshot["completed_minor_keys"],
            ["between.collect", "between.evaluate", "between.create"],
        )

    def test_multi_connection_detail_uses_stable_order_context(self) -> None:
        context = _context()
        context["orders"] = [
            {
                "order_id": f"order_{index}",
                "bottom_layer_id": f"Source {index}",
                "top_layer_id": f"Target {index}",
                "index": index,
            }
            for index in range(1, 4)
        ]
        context["order_count"] = 3
        snapshot = {
            "major_key": "between",
            "active_minor_key": "between.collect",
            "completed_minor_keys": [],
            "detail": "",
            "state": "running",
        }
        snapshot = ui._network_progress_after_movement_event(
            snapshot,
            context,
            {
                "kind": "step_completed",
                "order_id": "order_2",
                "step_index": 4,
                "met_pair_count": 8,
            },
        )
        self.assertEqual(
            snapshot["detail"],
            "Connection 2/3: Source 2 → Target 2 · Step 4 · 8 encounters",
        )

    def test_saving_success_failure_and_rerun_views(self) -> None:
        context = _context()
        snapshot = {
            "major_key": "within",
            "active_minor_key": None,
            "completed_minor_keys": ["within.collect", "within.create"],
            "detail": "",
            "state": "running",
        }
        snapshot = ui._network_progress_after_phase(
            snapshot, context, "Build result package"
        )
        self.assertEqual(snapshot["active_minor_key"], "saving.package")
        snapshot = ui._advance_network_progress(
            snapshot,
            context,
            major_key="saving",
            active_minor_key="saving.publish",
            detail="Saving the network to the active project",
        )
        self.assertEqual(snapshot["completed_minor_keys"], ["saving.package"])

        success = ui._terminal_network_progress_snapshot(
            snapshot,
            state="success",
            label="Network build complete",
            description="5 connections created and saved to the active project.",
        )
        first_view, first_state = ui._build_network_run_progress_view(
            success, context, {}
        )
        rerun_view, _ = ui._build_network_run_progress_view(
            success, context, first_state
        )
        self.assertEqual(first_view.state, "success")
        self.assertEqual(first_view.transition, "enter")
        self.assertEqual(rerun_view.transition, "steady")

        failure = ui._terminal_network_progress_snapshot(
            snapshot,
            state="error",
            label="Network built but could not be saved",
            description=ui._network_run_failure_description(
                "disk unavailable", publication=True
            ),
        )
        failure_view, _ = ui._build_network_run_progress_view(
            failure, context, {}
        )
        self.assertEqual(failure_view.state, "error")
        self.assertIn("could not be saved", failure_view.major_description)

        execution_failure = ui._terminal_network_progress_snapshot(
            snapshot,
            state="error",
            label="Network build stopped",
            description=ui._network_run_failure_description(
                "Locked agent data is required"
            ),
        )
        execution_view, _ = ui._build_network_run_progress_view(
            execution_failure, context, {}
        )
        self.assertEqual(execution_view.major_label, "Network build stopped")
        self.assertIn("agent population", execution_view.major_description)

    def test_dynamic_detail_is_html_escaped_by_shared_renderer(self) -> None:
        context = _context()
        snapshot = ui._initial_network_progress_snapshot(context)
        snapshot["detail"] = "<script>alert('x')</script>"
        view, _ = ui._build_network_run_progress_view(snapshot, context, {})
        rendered = run_progress_view_html(view)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)

    def test_detail_refreshes_are_throttled_but_semantic_changes_are_immediate(self) -> None:
        context = _context()
        snapshot = ui._network_progress_after_phase(
            ui._initial_network_progress_snapshot(context),
            context,
            "Isolated layer execution",
        )
        state = _SessionState(
            network_run_progress_context=context,
            network_run_progress_snapshot=snapshot,
            network_run_progress_ui_state={},
        )
        original_host = ui._NETWORK_RUN_PROGRESS_HOST
        original_render_at = ui._NETWORK_RUN_PROGRESS_LAST_RENDER_AT
        original_signature = ui._NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE
        try:
            ui._NETWORK_RUN_PROGRESS_HOST = object()
            ui._NETWORK_RUN_PROGRESS_LAST_RENDER_AT = 0.0
            ui._NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE = None
            with (
                mock.patch.object(ui.st, "session_state", state),
                mock.patch.object(ui, "render_run_progress") as render,
                mock.patch.object(ui.time, "monotonic", side_effect=[1.0, 1.1, 1.1]),
            ):
                ui._refresh_network_run_progress(force=True)
                state["network_run_progress_snapshot"] = {
                    **snapshot,
                    "detail": "Type 1/2: Researchers · Step 2 · 3 encounters",
                }
                ui._refresh_network_run_progress()
                state["network_run_progress_snapshot"] = (
                    ui._advance_network_progress(
                        snapshot,
                        context,
                        major_key="within",
                        active_minor_key="within.create",
                        detail="Creating within-type connections",
                    )
                )
                ui._refresh_network_run_progress()

            self.assertEqual(render.call_count, 2)
        finally:
            ui._NETWORK_RUN_PROGRESS_HOST = original_host
            ui._NETWORK_RUN_PROGRESS_LAST_RENDER_AT = original_render_at
            ui._NETWORK_RUN_PROGRESS_LAST_SEMANTIC_SIGNATURE = original_signature


if __name__ == "__main__":
    unittest.main()
