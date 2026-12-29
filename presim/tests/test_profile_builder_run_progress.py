from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from unittest import mock


PRESIM_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PRESIM_ROOT.parent
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from pre_simulation.profile_builder import ui
from pre_simulation.shared.run_progress_panel import run_progress_view_html


class _SessionState(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


class _OptimizerWidgetStub:
    def __init__(self, session_state: _SessionState) -> None:
        self.session_state = session_state

    def slider(self, _label, **kwargs):
        return self.session_state[kwargs["key"]]

    def number_input(self, _label, **kwargs):
        return self.session_state[kwargs["key"]]


def _orders() -> list[dict[str, object]]:
    return [
        {
            "order_id": "O1",
            "agent_type": "Researchers",
            "requirements": {"optimizer_input": {"population": {"N": 40}}},
        },
        {
            "order_id": "O2",
            "agent_type": "Policymakers",
            "requirements": {"optimizer_input": {"population": {"N": 60}}},
        },
    ]


class ProfileRunProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = ui._profile_progress_context_from_orders(
            _orders(), project_name="Project Alpha"
        )

    def test_advanced_optimizer_widget_state_survives_hiding(self) -> None:
        original_st = ui.st
        state = _SessionState(optimizer_beta=1.0)
        ui.st = _OptimizerWidgetStub(state)
        try:
            self.assertEqual(
                ui._optimizer_slider(
                    "Exploration bias (β)",
                    key="optimizer_beta",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    disabled=False,
                    help_text="",
                    persist_when_hidden=True,
                ),
                1.0,
            )
            state["optimizer_advanced_widget_optimizer_beta"] = 0.4
            ui._optimizer_slider(
                "Exploration bias (β)",
                key="optimizer_beta",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                disabled=False,
                help_text="",
                persist_when_hidden=True,
            )
            self.assertEqual(state["optimizer_beta"], 0.4)

            del state["optimizer_advanced_widget_optimizer_beta"]
            self.assertEqual(
                ui._optimizer_slider(
                    "Exploration bias (β)",
                    key="optimizer_beta",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    disabled=False,
                    help_text="",
                    persist_when_hidden=True,
                ),
                0.4,
            )
        finally:
            ui.st = original_st

    def test_initial_and_multi_configuration_progress(self) -> None:
        snapshot = ui._initial_profile_progress_snapshot(self.context)
        self.assertEqual(snapshot["major_key"], "preparing")
        self.assertEqual(snapshot["active_minor_key"], "preparing.load")
        self.assertEqual(snapshot["detail"], "2 configurations · 100 requested agents")

        snapshot = ui._advance_profile_progress(
            snapshot,
            major_key="generating",
            active_minor_key="generating.process",
            detail="Starting the batch",
        )
        snapshot = ui._profile_progress_after_child_snapshot(
            snapshot,
            self.context,
            {"step": 18, "accepted_count": 24, "target_size": 40},
            order_id="O1",
        )
        self.assertIn("Configuration 1/2: Researchers", snapshot["detail"])
        self.assertIn("Step 18 · 24/40 accepted", snapshot["detail"])

        snapshot = ui._profile_progress_after_child_snapshot(
            snapshot,
            self.context,
            {
                "phase": "builder_progress",
                "profiles_built": 30,
                "total_profiles": 60,
                "paths_completed": 4,
                "unique_paths": 9,
            },
            order_id="O2",
        )
        self.assertIn("Configuration 2/2: Policymakers", snapshot["detail"])
        self.assertIn("30/60 profiles · 4/9 paths", snapshot["detail"])

    def test_waiting_mmr_and_resume_states(self) -> None:
        snapshot = ui._advance_profile_progress(
            ui._initial_profile_progress_snapshot(self.context),
            major_key="generating",
            active_minor_key="generating.process",
        )
        waiting = ui._profile_progress_after_child_snapshot(
            snapshot,
            self.context,
            {"step": 100, "accepted_count": 34, "target_size": 40},
            order_id="O1",
            event_kind="stage1_extension_required",
        )
        self.assertEqual(waiting["state"], "waiting")
        view, _ = ui._build_profile_run_progress_view(
            waiting, self.context, {}
        )
        self.assertEqual(view.state, "waiting")
        self.assertEqual(view.major_label, "Population build needs a decision")

        resumed = ui._advance_profile_progress(
            waiting,
            major_key="generating",
            active_minor_key="generating.process",
            detail="Continuing population matching",
        )
        self.assertEqual(resumed["state"], "running")

        mmr = ui._profile_progress_after_child_snapshot(
            resumed,
            self.context,
            {
                "phase": "stage2_mmr",
                "selected_count": 32,
                "target_size": 40,
            },
            order_id="O1",
        )
        self.assertIn("Selecting final profiles · 32/40 selected", mmr["detail"])

    def test_progress_is_monotonic_and_ignores_old_events(self) -> None:
        snapshot = ui._advance_profile_progress(
            ui._initial_profile_progress_snapshot(self.context),
            major_key="saving",
            active_minor_key="saving.publish",
            detail="Publishing",
        )
        self.assertEqual(snapshot["completed_minor_keys"], ["saving.package"])

        stale = ui._profile_progress_after_child_snapshot(
            snapshot,
            self.context,
            {"step": 2, "accepted_count": 1, "target_size": 40},
            order_id="O1",
        )
        self.assertEqual(stale, snapshot)

        repeated = ui._advance_profile_progress(
            snapshot,
            major_key="saving",
            active_minor_key="saving.package",
            detail="Old packaging event",
        )
        self.assertEqual(repeated, snapshot)

    def test_terminal_states_and_rerun_transition(self) -> None:
        snapshot = ui._advance_profile_progress(
            ui._initial_profile_progress_snapshot(self.context),
            major_key="saving",
            active_minor_key="saving.publish",
        )
        success = ui._terminal_profile_progress_snapshot(
            snapshot,
            state="success",
            label="Population build complete",
            description="100 agents were saved to the active project.",
        )
        first_view, first_state = ui._build_profile_run_progress_view(
            success, self.context, {}
        )
        rerun_view, _ = ui._build_profile_run_progress_view(
            success, self.context, first_state
        )
        self.assertEqual(first_view.transition, "enter")
        self.assertEqual(rerun_view.transition, "steady")

        publication = ui._terminal_profile_progress_snapshot(
            snapshot,
            state="error",
            label="Population built but could not be saved",
            description=ui._profile_run_failure_description(
                "disk unavailable", publication=True
            ),
        )
        publication_view, _ = ui._build_profile_run_progress_view(
            publication, self.context, {}
        )
        self.assertIn("could not be saved", publication_view.major_description)

        cancelled = ui._terminal_profile_progress_snapshot(
            snapshot,
            state="cancelled",
            label="Population build cancelled",
            description="The run stopped before publication.",
        )
        cancelled_view, _ = ui._build_profile_run_progress_view(
            cancelled, self.context, {}
        )
        self.assertEqual(cancelled_view.state, "cancelled")

    def test_dynamic_detail_is_html_escaped(self) -> None:
        snapshot = ui._initial_profile_progress_snapshot(self.context)
        snapshot["detail"] = "<script>alert('x')</script>"
        view, _ = ui._build_profile_run_progress_view(
            snapshot, self.context, {}
        )
        rendered = run_progress_view_html(view)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)

    def test_fragment_local_progress_host_renders_durable_detail_updates(self) -> None:
        snapshot = ui._advance_profile_progress(
            ui._initial_profile_progress_snapshot(self.context),
            major_key="generating",
            active_minor_key="generating.process",
            detail="Step 1",
        )
        state = _SessionState(
            profile_run_progress_context=self.context,
            profile_run_progress_snapshot=snapshot,
            profile_run_progress_ui_state={},
        )
        host = object()
        with (
            mock.patch.object(ui.st, "session_state", state),
            mock.patch.object(ui, "render_run_progress") as render,
        ):
            ui._render_profile_run_progress_card(host)
            state["profile_run_progress_snapshot"] = {
                **snapshot,
                "detail": "Step 2",
            }
            ui._render_profile_run_progress_card(host)
        self.assertEqual(render.call_count, 2)
        self.assertTrue(all(call.args[0] is host for call in render.call_args_list))

    def test_fit_charts_explain_errors_and_hide_count_trace_by_default(self) -> None:
        history = [
            {
                "step": 0,
                "best_e_inf": 0.2,
                "fit_metrics": {"e_inf": 0.3, "e_1": 0.1, "e_count": 4},
            },
            {
                "step": 1,
                "best_e_inf": 0.1,
                "fit_metrics": {"e_inf": 0.15, "e_1": 0.05, "e_count": 2},
            },
        ]
        figure = ui.ChartType.stage1_fit_trend(history)
        self.assertEqual(
            [trace.name for trace in figure.data],
            [
                "Maximum proportion error (E∞)",
                "Average proportion error (E₁)",
                "Best maximum error (best E∞)",
                "Maximum count error (E_count)",
            ],
        )
        count_trace = figure.data[-1]
        self.assertEqual(count_trace.visible, "legendonly")
        self.assertEqual(count_trace.yaxis, "y2")
        self.assertEqual(figure.layout.yaxis2.title.text, "Count error")

    def test_live_table_uses_persisted_order_agent_type(self) -> None:
        history = [{"marginals": [{"var_name": "age", "value": "a", "target": 1.0, "achieved": 1.0}]}]
        with (
            mock.patch.object(ui, "build_stage1_target_fit_rows", return_value=[] ) as rows,
            mock.patch.object(ui, "_render_dataframe"),
            mock.patch.object(ui.st, "markdown"),
        ):
            ui._render_live_fit_table(history, [], agent_type="Researchers")
        rows.assert_called_once_with("Researchers", history[-1]["marginals"])

    def test_population_health_plots_natural_log_counts_with_zero_floor(self) -> None:
        figure = ui.ChartType.stage1_population_trend(
            [
                {"step": 0, "accepted_count": 0, "alive_count": 10},
                {"step": 1, "accepted_count": 1, "alive_count": 0},
            ]
        )
        self.assertEqual(
            [trace.name for trace in figure.data],
            ["ln(Accepted profiles)", "ln(Alive paths)"],
        )
        self.assertEqual(
            list(figure.data[0].y),
            [math.log(0.00001), math.log(1)],
        )
        self.assertEqual(
            list(figure.data[1].y),
            [math.log(10), math.log(0.00001)],
        )
        self.assertEqual(figure.layout.yaxis.title.text, "Natural log of count")


if __name__ == "__main__":
    unittest.main()
