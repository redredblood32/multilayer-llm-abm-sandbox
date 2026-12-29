from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path
from unittest import mock


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

NETWORK_BUILDER_ROOT = (
    PRESIM_ROOT / "pre_simulation" / "network_builder"
)
ACTIVE_UI_FILES = (
    NETWORK_BUILDER_ROOT / "interface_network_toolbox.py",
    NETWORK_BUILDER_ROOT / "llm" / "llm_config_panel_network_engine.py",
)


def _streamlit_calls(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if isinstance(owner, ast.Name) and owner.id == "st":
            calls.add(node.func.attr)
    return calls


def _network_builder_flat_dark_css() -> str:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name)
            and target.id == "NETWORK_BUILDER_FLAT_DARK_CSS"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("Network Builder flat-dark CSS constant is missing")


class NetworkBuilderUIPolicyTests(unittest.TestCase):
    def test_flat_dark_css_is_page_scoped_and_mounted(self) -> None:
        source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
        css = _network_builder_flat_dark_css()

        self.assertIn(".stApp:has(.network-builder-flat-page-marker)", css)
        self.assertIn("body:has(.network-builder-flat-page-marker)", css)
        self.assertIn("class='network-builder-flat-page-marker'", source)
        self.assertIn(
            "st.markdown(NETWORK_BUILDER_FLAT_DARK_CSS, unsafe_allow_html=True)",
            source,
        )

    def test_flat_dark_css_uses_the_canonical_visual_contract(self) -> None:
        css = _network_builder_flat_dark_css()

        for declaration in (
            "--network-flat-bg: #000000",
            "--network-flat-surface: #050505",
            "--network-flat-raised: #090909",
            "--network-flat-border: #242424",
            "--network-flat-border-strong: #343434",
            "--network-flat-text: #f5f5f5",
            "--network-flat-soft: #c8c8c8",
            "--network-flat-muted: #8d8d8d",
            "--network-flat-accent: #8fb7ff",
            "border-radius: 2px",
            "background: #f5f5f5",
            "background: #141414",
            "outline: 2px solid var(--network-flat-accent)",
        ):
            with self.subTest(declaration=declaration):
                self.assertIn(declaration, css)

        normalized_css = css.casefold()
        for forbidden_effect in (
            "linear-gradient",
            "radial-gradient",
            "backdrop-filter",
            "drop-shadow",
            "text-shadow",
            "#ff4b4b",
        ):
            with self.subTest(forbidden_effect=forbidden_effect):
                self.assertNotIn(forbidden_effect, normalized_css)

        shadow_values = re.findall(r"box-shadow\s*:\s*([^;]+);", css)
        self.assertTrue(shadow_values)
        self.assertEqual(
            {value.strip() for value in shadow_values},
            {"none"},
        )

    def test_flat_dark_css_covers_network_builder_ui_chrome(self) -> None:
        css = _network_builder_flat_dark_css()

        for selector in (
            'div[data-testid="stButton"] button',
            '[data-testid="stFileUploaderDropzone"]',
            'div[data-baseweb="select"] > div',
            '[data-testid="stCheckbox"]',
            'button[role="switch"]',
            'div[data-baseweb="slider"] [role="slider"]',
            'div[data-testid="stDataFrame"]',
            '[data-testid="stExpander"]',
            '[data-testid="stAlert"]',
            '[data-testid="stBadge"]',
            '[data-testid="stSidebarNav"]',
            '[data-baseweb="popover"]',
            '[data-testid="stToast"]',
            ".mp-run-card",
        ):
            with self.subTest(selector=selector):
                self.assertIn(selector, css)

    def test_flat_dark_css_does_not_target_charts_or_graphs(self) -> None:
        css = _network_builder_flat_dark_css().casefold()

        for chart_selector in (
            "plotly",
            "pyplot",
            "stimage",
            "modebar",
            "canvas",
            "svg",
        ):
            with self.subTest(chart_selector=chart_selector):
                self.assertNotIn(chart_selector, css)

        marker = re.escape(".stApp:has(.network-builder-flat-page-marker)")
        self.assertNotRegex(css, rf"{marker}\s+button:focus-visible")
        self.assertNotRegex(css, rf"{marker}\s+a:focus-visible")

    def test_active_ui_has_no_persistent_alert_components(self) -> None:
        for path in ACTIVE_UI_FILES:
            with self.subTest(path=path.name):
                calls = _streamlit_calls(path)
                self.assertFalse({"info", "warning", "success"} & calls)

    def test_run_progress_uses_shared_card_without_legacy_log(self) -> None:
        interface_path = NETWORK_BUILDER_ROOT / "interface_network_toolbox.py"
        source = interface_path.read_text(encoding="utf-8")
        self.assertIn("render_run_progress", source)
        self.assertNotIn("Technical build log", source)
        self.assertNotIn("network_run_log_entries", source)
        self.assertNotIn("_render_network_execution_log_section", source)
        self.assertNotIn("progress", _streamlit_calls(interface_path))

    def test_technical_log_and_legacy_review_renderers_are_removed(self) -> None:
        source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
        self.assertNotIn("Technical build log", source)
        for legacy_name in (
            "_render_between_layer_orders_review",
            "_render_inter_layer_order_card",
            "_render_final_network_review",
        ):
            self.assertNotIn(f"def {legacy_name}", source)

    def test_pending_toast_is_rendered_for_two_seconds_and_consumed_once(self) -> None:
        from pre_simulation.network_builder import interface_network_toolbox as ui

        state: dict[str, object] = {
            "network_pending_toast": {
                "message": "Connection saved",
                "icon": ":material/check_circle:",
            }
        }
        with (
            mock.patch.object(ui.st, "session_state", state),
            mock.patch.object(ui.st, "toast") as toast,
        ):
            ui._render_pending_network_toast()
            ui._render_pending_network_toast()

        toast.assert_called_once_with(
            "Connection saved",
            icon=":material/check_circle:",
            duration=2,
        )
        self.assertNotIn("network_pending_toast", state)

    def test_population_summaries_cover_project_and_manual_sources(self) -> None:
        from pre_simulation.network_builder import interface_network_toolbox as ui

        base = {"agent_count": 8, "type_summary": {"A": 4, "B": 4}}
        project_rows = ui._population_summary_rows(
            {**base, "is_grounding_manifest": True},
            source_label="Project Alpha",
        )
        manual_rows = ui._population_summary_rows(
            {**base, "is_grounding_manifest": False, "normalized_export_ready": False},
            source_label="Uploaded file",
        )
        self.assertEqual(dict(project_rows)["Pathways"], "Yes")
        self.assertEqual(dict(manual_rows)["Pathways"], "No")
        self.assertEqual(dict(project_rows)["Agent types"], 2)

    def test_connection_summary_handles_no_llm_and_mixed_rules(self) -> None:
        from pre_simulation.network_builder import interface_network_toolbox as ui

        all_no_llm = ui._connection_assignment_rows(
            {"A": {"name": "no_llm"}, "B": {"name": "no_llm"}}
        )
        mixed = ui._connection_assignment_rows(
            {
                "A": {"name": "no_llm"},
                "B": {"name": "homophily", "include_profiles": True},
            }
        )
        self.assertTrue(all(row["Profiles"] == "N/A" for row in all_no_llm))
        self.assertEqual({row["Profiles"] for row in mixed}, {"N/A", "Yes"})

    def test_between_type_summary_handles_zero_one_and_multiple_connections(self) -> None:
        from pre_simulation.network_builder import interface_network_toolbox as ui

        order = {
            "bottom_layer_id": "A",
            "top_layer_id": "B",
            "bottom_movement": {"module_id": "random_walk"},
            "top_movement": {"module_id": "random_walk"},
            "logic_config": {
                "enabled_modules": [
                    {"module_id": "density", "params": {"ideal_density": 0.3}}
                ],
                "operators": [],
            },
            "connection_contract": {"name": "no_llm"},
        }
        self.assertEqual(ui._between_type_order_rows([]), [])
        self.assertEqual(len(ui._between_type_order_rows([order])), 1)
        self.assertEqual(len(ui._between_type_order_rows([order, order])), 2)

    def test_locked_llm_and_result_diagnostic_view_models(self) -> None:
        from pre_simulation.network_builder import interface_network_toolbox as ui
        from pre_simulation.network_builder.llm import llm_config_panel_network_engine as panel

        summary = dict(
            panel._locked_llm_summary_rows(
                {
                    "provider": "openrouter",
                    "model": "test/model",
                    "concurrent_requests": 7,
                }
            )
        )
        self.assertEqual(summary["Provider"], "OpenRouter")
        self.assertEqual(summary["Model"], "test/model")
        self.assertEqual(summary["Concurrency"], 7)

        self.assertEqual(
            ui._result_diagnostic_counts({"connection_mode": "encounter_bidirectional"}),
            {"attempts": 0, "retries": 0, "repaired": 0, "exhausted": 0},
        )
        self.assertEqual(
            ui._result_diagnostic_counts(
                {
                    "llm_attempt_count": 4,
                    "llm_retry_count": 2,
                    "llm_repaired_response_count": 1,
                    "llm_failed_request_count": 1,
                }
            ),
            {"attempts": 4, "retries": 2, "repaired": 1, "exhausted": 1},
        )


if __name__ == "__main__":
    unittest.main()
