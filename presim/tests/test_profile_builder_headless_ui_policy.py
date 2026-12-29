from __future__ import annotations

import ast
from pathlib import Path


UI_PATH = (
    Path(__file__).resolve().parents[1]
    / "pre_simulation"
    / "profile_builder"
    / "ui.py"
)


def _tree() -> ast.Module:
    return ast.parse(UI_PATH.read_text(encoding="utf-8"))


def _function(name: str) -> ast.FunctionDef:
    return next(
        node
        for node in _tree().body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_ui_does_not_advance_controllers_or_publish() -> None:
    forbidden = {
        "advance_run",
        "advance_profile_order_batch",
        "create_run_controller",
        "create_profile_order_batch",
        "resolve_stage1_budget_extension",
        "publish_profile_batch",
    }
    called = {
        node.func.id
        for node in ast.walk(_tree())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not (forbidden & called)
    source = UI_PATH.read_text(encoding="utf-8")
    assert "active_run_controller" not in source
    assert "active_batch_controller" not in source


def test_live_renderer_contains_one_timed_streamlit_fragment() -> None:
    function = _function("render_profile_live_run_fragment")
    nested = next(
        node
        for node in function.body
        if isinstance(node, ast.FunctionDef) and node.name == "_live_run_fragment"
    )
    decorator = nested.decorator_list[0]
    assert isinstance(decorator, ast.Call)
    assert isinstance(decorator.func, ast.Attribute)
    assert decorator.func.attr == "fragment"
    run_every = next(
        keyword.value for keyword in decorator.keywords if keyword.arg == "run_every"
    )
    assert isinstance(run_every, ast.IfExp)
    assert isinstance(run_every.body, ast.Constant)
    assert run_every.body.value == 2.0


def test_fragment_controls_use_durable_apis_and_identity_keys() -> None:
    source = ast.get_source_segment(
        UI_PATH.read_text(encoding="utf-8"),
        _function("render_profile_live_run_fragment"),
    )
    decision_source = ast.get_source_segment(
        UI_PATH.read_text(encoding="utf-8"),
        _function("_render_headless_stage1_decision"),
    )
    assert "request_profile_cancel" in source
    assert 'key=f"profile_cancel:{run_id}"' in source
    assert decision_source.count("submit_profile_decision(") == 2
    assert "{run_id}:{decision_id}" in decision_source
    assert "expected_revision" in decision_source


def test_terminal_transition_is_guarded_before_one_full_rerun() -> None:
    source = UI_PATH.read_text(encoding="utf-8")
    assert "profile_terminal_rerun_marker" in source
    assert "terminal_marker = (run_id, state.revision)" in source
    assert "st.rerun()" in source
    assert "st.rerun(scope=\"fragment\")" in source
