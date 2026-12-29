from __future__ import annotations

import ast
import unittest
from pathlib import Path


PRESIM_ROOT = Path(__file__).resolve().parents[1]
PROFILE_BUILDER_ROOT = PRESIM_ROOT / "pre_simulation" / "profile_builder"
ACTIVE_UI_FILES = (
    PROFILE_BUILDER_ROOT / "ui.py",
    PROFILE_BUILDER_ROOT / "llm" / "llm_config_panel_data_sampler.py",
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


def _function_source(path: Path, function_name: str) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and item.name == function_name
    )
    return ast.get_source_segment(source, node) or ""


def _literal_assignment(path: Path, assignment_name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        item
        for item in tree.body
        if (
            isinstance(item, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == assignment_name for target in item.targets)
        )
        or (
            isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
            and item.target.id == assignment_name
        )
    )
    return ast.literal_eval(node.value)


class ProfileBuilderUIPolicyTests(unittest.TestCase):
    def test_optimizer_defaults_match_product_policy(self) -> None:
        defaults = _literal_assignment(ACTIVE_UI_FILES[0], "DEFAULT_SECTION_PARAMS")
        self.assertEqual(defaults["steering"]["eta"], 5.0)
        self.assertEqual(defaults["steering"]["kappa"], 6.8)
        self.assertEqual(defaults["mmr"]["lambda_mmr"], 0.20)
        self.assertEqual(defaults["mmr"]["gamma_mmr"], 0.50)
        self.assertEqual(defaults["mmr"]["log_epsilon"], 1e-8)
        self.assertEqual(defaults["termination"]["T_max"], 100)

    def test_optimizer_panel_keeps_all_nonlegacy_controls_grouped_by_stage(self) -> None:
        panel_source = _function_source(
            ACTIVE_UI_FILES[0], "_build_parameter_payload_panel"
        )
        expected_labels = {
            "Under-representation boost (η)",
            "Over-representation penalty (κ)",
            "Population-balance penalty (γMMR)",
            "Maximum sampling steps (Tmax)",
            "Steering tolerance (δ)",
            "Exploration bias (β)",
            "Steering sensitivity (α)",
            "Maximum proportion error (ε∞)",
            "Average proportion error (ε₁)",
            "Stall-detection window (L)",
            "Minimum fit improvement (εstall)",
            "Minimum shortage improvement (εS)",
            "Minimum effective-sample ratio (ρmin)",
            "Low-ratio detection window (Ldeg)",
            "Recovery duration (Lreset)",
            "Relevance–diversity balance (λMMR)",
            "Log safety constant (ε)",
        }
        for label in expected_labels:
            with self.subTest(label=label):
                self.assertIn(label, panel_source)
        self.assertNotIn('st.toggle(', panel_source)
        self.assertNotIn("Advanced settings", panel_source)
        self.assertNotIn("Maximum count error (δ∞)", panel_source)
        self.assertNotIn("Matching method", panel_source)
        self.assertNotIn("Final count tolerance", panel_source)
        self.assertIn("Stage 1", panel_source)
        self.assertIn("Stage 2", panel_source)
        stage_two = panel_source.index("Stage 2")
        for label in (
            "Relevance–diversity balance (λMMR)",
            "Population-balance penalty (γMMR)",
            "Log safety constant (ε)",
        ):
            self.assertGreater(panel_source.index(label), stage_two)
        for label in expected_labels - {
            "Relevance–diversity balance (λMMR)",
            "Population-balance penalty (γMMR)",
            "Log safety constant (ε)",
        }:
            self.assertLess(panel_source.index(label), stage_two)

        render_source = _function_source(
            ACTIVE_UI_FILES[0], "render_optimizer_setup_section"
        )
        self.assertIn("_hidden_optimizer_mode()", render_source)
        self.assertIn("_build_parameter_payload_panel", render_source)
        self.assertNotIn("_render_optimizer_mode_section", render_source)
        self.assertNotIn("_build_parameter_payload(", render_source)

    def test_optimizer_defaults_are_only_initialized_when_missing(self) -> None:
        ensure_source = _function_source(
            ACTIVE_UI_FILES[0], "ensure_profile_ui_session_state"
        )
        self.assertIn("if key not in st.session_state", ensure_source)

    def test_legacy_count_threshold_is_not_exposed_but_count_diagnostics_remain(self) -> None:
        source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
        self.assertNotIn("δ∞", source)
        self.assertIn('"Maximum count error (E_count)"', source)

    def test_locked_optimizer_summary_omits_legacy_fields(self) -> None:
        summary_source = _function_source(
            ACTIVE_UI_FILES[0], "_config_summary_dataframe"
        )
        self.assertNotIn('"mode"', summary_source)
        self.assertNotIn('"final_count_tolerance"', summary_source)

    def test_active_ui_has_no_persistent_status_alerts(self) -> None:
        for path in ACTIVE_UI_FILES:
            with self.subTest(path=path.name):
                calls = _streamlit_calls(path)
                self.assertFalse({"info", "success", "warning"} & calls)

    def test_shared_card_replaces_legacy_percentage_progress(self) -> None:
        interface_path = ACTIVE_UI_FILES[0]
        source = interface_path.read_text(encoding="utf-8")
        self.assertIn("render_run_progress", source)
        self.assertNotIn("_render_live_progress_diagnostics", source)
        self.assertNotIn("progress", _streamlit_calls(interface_path))

    def test_results_and_internal_histories_remain_available(self) -> None:
        source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
        self.assertIn("def render_final_result_section", source)
        self.assertIn("run_progress_history", source)
        self.assertIn("run_stage2_progress_history", source)
        self.assertIn("run_builder_progress_history", source)

    def test_live_dashboard_is_table_first_and_uses_the_split_layout(self) -> None:
        source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
        tree = ast.parse(source)
        split_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
                and node.func.attr == "columns"
                and node.args
                and isinstance(node.args[0], ast.List)
            ):
                split_calls.append(
                    [
                        element.value
                        for element in node.args[0].elts
                        if isinstance(element, ast.Constant)
                    ]
                )
        self.assertIn([0.3, 0.7], split_calls)
        self.assertIn("build_stage1_target_fit_rows", source)
        self.assertIn("build_stage1_mmr_comparison_rows", source)
        self.assertIn("live_s1_fit", source)
        self.assertIn("live_s1_population", source)
        self.assertIn("live_s2_fit", source)
        self.assertIn("live_s2_scoring", source)
        self.assertIn("live_s2_pool", source)
        self.assertNotIn("marginals_bar", source)
        self.assertNotIn("compute_tvd_scores", source)


if __name__ == "__main__":
    unittest.main()
