from __future__ import annotations

import ast
from pathlib import Path


PRESIM_ROOT = Path(__file__).resolve().parents[1]
PATHWAY_BUILDER_ROOT = PRESIM_ROOT / "pre_simulation" / "pathway_builder"
ACTIVE_UI_FILES = (
    PATHWAY_BUILDER_ROOT / "memory_pathway_ui.py",
    PATHWAY_BUILDER_ROOT / "llm" / "llm_config_panel_memory_pathway.py",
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


def test_active_pathway_ui_has_no_persistent_status_alerts() -> None:
    for path in ACTIVE_UI_FILES:
        assert not ({"info", "warning", "success"} & _streamlit_calls(path))


def test_pathway_progress_uses_the_shared_renderer_and_keeps_task_map() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert "_INFUSION_PROGRESS_PHASES" in source
    assert "def _render_infusion_run_progress" in source
    assert "_INFUSION_PROGRESS_CSS" not in source
    assert "from pre_simulation.shared.run_progress_panel import" in source
    assert "render_run_progress" in source


def test_streamlit_is_a_read_and_command_boundary_for_pathway_execution() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert "render_pathway_live_run_fragment" in source
    assert "@st.fragment(run_every=2.0 if run_is_nonterminal else None)" in source
    assert (
        "@st.fragment(run_every=0.5 if (run_is_nonterminal or preview_settling) else None)"
        in source
    )
    assert 'stamp - float(cached_attempt.get("read_at", 0.0)) >= 2.0' in source
    assert "start_pathway_run(" in source
    assert "request_pathway_cancel(" in source
    assert "confirm_pathway_classifier_workload(" in source
    assert "def _advance_infusion_controller" not in source
    assert "def _finalize_durable_completed_infusion" not in source
    assert "pre_simulation_project_store.publish(" not in source


def test_pathway_subagent_previews_poll_incrementally_per_slot() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert 'known_revisions=cache["revisions"]' in source
    assert 'f"pathway_preview_cache:{active_project.project_id}:{attempt_id}"' in source
    assert 'cache["entries"][slot_index]' in source
    assert '_PATHWAY_PREVIEW_SETTLE_SECONDS' in source
    assert 'f"pathway_preview_terminal_stamp:{attempt_id}"' in source
    assert 'snapshot.get("revision"' not in source


def test_pathway_live_results_include_bounded_depth_and_subagent_views() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert '"Subagents"' in source
    assert "height=_DEPTH_SUMMARY_PANEL_HEIGHT" in source
    assert 'key="pathway_depth_summary_scroll"' in source
    assert 'height=520, key=f"pathway_subagent_cards_{attempt_id}"' in source
    assert "render_survey_progress_grid(" in source
    assert "read_pathway_request_previews(" in source


def test_streamlit_is_a_read_and_command_boundary_for_profile_chat() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert "_render_profile_chat_live_fragment" in source
    assert "_render_profile_chat_composer_fragment" in source
    assert "start_profile_chat_turn(" in source
    assert "request_profile_chat_cancel(" in source
    assert "retry_profile_chat_turn(" in source
    assert "finalize_failed_profile_chat_cancel(" in source
    for forbidden in (
        "LLMrouter",
        "PlannerAgent",
        "DecompositionAgent",
        "ChatRAG(",
        "prepare_chat_memory(",
        "chat_agent_detailed(",
        "create_runtime_master_plan(",
        "complete_runtime_task(",
        "fail_runtime_task(",
        "retry_runtime_task(",
        "cancel_runtime_plan(",
    ):
        assert forbidden not in source

    profile_chat_root = PATHWAY_BUILDER_ROOT / "profile_chat"
    for path in profile_chat_root.rglob("*.py"):
        worker_source = path.read_text(encoding="utf-8")
        assert "import streamlit" not in worker_source
        assert "memory_pathway_ui" not in worker_source


def test_profile_chat_conversation_selection_is_deferred_before_widget() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
    function_start = source.index("def _render_chat_with_profile(")
    function_end = source.index("\ndef ", function_start + 1)
    function_source = source[function_start:function_end]
    widget_start = function_source.index(
        "selected_conversation_id = st.selectbox("
    )

    assert (
        "pending_conversation_id = st.session_state.pop("
        in function_source[:widget_start]
    )
    assert (
        "st.session_state[pending_conversation_selector_key] = ("
        in function_source[widget_start:]
    )
    assert (
        "st.session_state[conversation_selector_key] ="
        not in function_source[widget_start:]
    )


def test_compact_feedback_and_actionable_errors_remain_available() -> None:
    main_source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
    llm_source = ACTIVE_UI_FILES[1].read_text(encoding="utf-8")

    assert "pathway_run_readiness_status" in main_source
    assert "render_status_badge" in main_source
    assert "show_success_toast" in main_source
    assert "render_status_badge" in llm_source
    assert "show_success_toast" in llm_source
    assert "error" in _streamlit_calls(ACTIVE_UI_FILES[0])
    assert "error" in _streamlit_calls(ACTIVE_UI_FILES[1])
    assert "json" not in _streamlit_calls(ACTIVE_UI_FILES[1])
    assert "The LLM configuration is ready for use." not in llm_source
    assert "A valid key is stored for this provider." not in llm_source
    assert '{provider_display} is ready.' not in llm_source


def test_terminal_progress_is_the_only_run_notice_renderer() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert 'st.session_state.pop("run_notice", None)' in source
    assert "st.success(run_notice)" not in source
    assert "pathway_terminal_copy" in source
    assert '"publication"' in source


def test_diagnostics_results_chat_and_exports_remain_rendered() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    for function_name in (
        "_render_algo_1_sampler_results",
        "_render_algo_2_redundancy_results",
        "_render_chat_with_profile",
    ):
        assert f"def {function_name}" in source
    for session_key in (
        "batch_output_path",
        "simulation_ready_output_path",
        "memory_pathway_bundle_output_path",
        "last_algo2_audit_table_rows",
    ):
        assert session_key in source


def test_population_controls_remain_without_redundant_summary_notes() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")
    assert "Profile publication from " not in source
    assert "detected Agent types\"" not in source
    assert "Searchable variables:" not in source
    assert '"Upload profile population manually"' in source
    assert '"Agent type for this pathway configuration"' in source
    assert '"**Imported population**"' in source
    assert '"Could not inspect uploaded population:' in source
    statuses = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "PathwayStatus" and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value in {"Available", "Loaded"}
    ]
    assert {node.args[0].value for node in statuses} == {"Available", "Loaded"}
    assert all(len(node.args) == 3 for node in statuses)


def test_pathway_generation_ui_explains_fixed_whole_agent_merge_cap() -> None:
    source = ACTIVE_UI_FILES[0].read_text(encoding="utf-8")

    assert '"Variable groups per LLM request"' not in source
    assert "PATHWAY_TEXT_MERGE_TOKEN_CAP" in source
    assert "Whole-agent pathway requests are merged sequentially" in source
    assert "An individual request over " in source


def test_live_preview_has_one_fragment_owner_and_current_width_api():
    source = ACTIVE_UI_FILES[0].read_text()
    assert "use_container_width" not in source
    render = next(node for node in ast.parse(source).body
                  if getattr(node, "name", "") == "render_pathway_live_run_fragment")
    # A nested timer and the parent timer can both render the keyed grid in one rerun.
    scheduled = [node for node in ast.walk(render) if isinstance(node, ast.FunctionDef)
                 and any("st.fragment" in ast.unparse(d) for d in node.decorator_list)]
    assert all(node in render.body for node in scheduled)
    assert sum(ast.unparse(node.func) == "_render_pathway_request_cards"
               for node in ast.walk(render) if isinstance(node, ast.Call)) == 1
