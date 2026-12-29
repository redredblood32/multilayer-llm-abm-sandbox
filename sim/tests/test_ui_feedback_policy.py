from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest

from simulation_engine.interface_designs import ui_feedback


ROOT = Path(__file__).resolve().parents[1]
INTERFACE_DIR = ROOT / "simulation_engine" / "interface_designs"
UI_FILES = (
    INTERFACE_DIR / "interface_v0.0004_1.py",
    INTERFACE_DIR / "abm_grid_design_section.py",
    INTERFACE_DIR / "abm_spawn_design.py",
    INTERFACE_DIR / "lifecycle_config_section.py",
    INTERFACE_DIR / "exposure_ui.py",
    INTERFACE_DIR / "sim_loop_config.py",
    INTERFACE_DIR / "cross_layer_plotly_editor.py",
)


def _streamlit_call(node: ast.Call, name: str) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
        and node.func.attr == name
    )


def _named_call(node: ast.Call, name: str) -> bool:
    return isinstance(node.func, ast.Name) and node.func.id == name


def _raw_exception_string(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "str"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in {"exc", "error"}
    )


def _check_guarded_guidance(tree: ast.Module, node: ast.Call, argument: ast.AST) -> None:
    # Exception text may be passed as guidance only through the shared validator.
    # Confirm that the caller imports that helper and unsafe input never reaches
    # either the default Streamlit sink or a provided slot.
    assert any(
        isinstance(statement, ast.ImportFrom)
        and statement.module == ui_feedback.__name__
        and any(alias.name == "render_issue" and not alias.asname for alias in statement.names)
        for statement in tree.body
    )
    assert len(node.args) == 3 and argument is node.args[2]
    severity, title = (ast.literal_eval(arg) for arg in node.args[:2])
    assert severity in {"warning", "error"}
    assert isinstance(title, str) and title.strip()
    assert all(keyword.arg == "target" for keyword in node.keywords)
    for technical_detail in (
        "ValueError: malformed descriptor",
        "Traceback (most recent call last)",
        "/Users/example/credentials",
        "2026-01-01T00:00:00",
        "Affected agents: ['agent-1', 'agent-2']",
        '{"internal": "diagnostic"}',
    ):
        slot = Mock()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ui_feedback, "st", slot)
            kwargs = {"target": slot} if node.keywords else {}
            with pytest.raises(ValueError, match="unsafe technical detail"):
                ui_feedback.render_issue(severity, title, str(ValueError(technical_detail)), **kwargs)
        assert slot.mock_calls == []


def test_ui_sources_guard_technical_exceptions_and_avoid_persistent_success() -> None:
    violations: list[str] = []
    for path in UI_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _streamlit_call(node, "success"):
                violations.append(f"{path.name}:{node.lineno}: st.success")
            is_primary_feedback = (
                _streamlit_call(node, "error")
                or _streamlit_call(node, "warning")
                or _named_call(node, "render_issue")
            )
            if not is_primary_feedback:
                continue
            feedback_values = [
                *node.args,
                *(keyword.value for keyword in node.keywords),
            ]
            for argument in feedback_values:
                if _raw_exception_string(argument):
                    if _named_call(node, "render_issue"):
                        _check_guarded_guidance(tree, node, argument)
                        continue
                    violations.append(
                        f"{path.name}:{node.lineno}: raw exception rendering"
                    )
    assert violations == []


def test_locked_json_is_only_rendered_through_approved_details_helper() -> None:
    violations: list[str] = []
    for path in UI_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not _streamlit_call(node, "json"):
                continue
            source = ast.get_source_segment(
                path.read_text(encoding="utf-8"),
                node,
            ) or ""
            if "locked" in source.casefold():
                violations.append(f"{path.name}:{node.lineno}")
    assert violations == []


def test_removed_noisy_copy_does_not_return() -> None:
    combined_source = "\n".join(
        path.read_text(encoding="utf-8") for path in UI_FILES
    )
    removed_fragments = (
        "Selected mode:",
        "Selected simulation type:",
        "Available tags (choose and append):",
        "Simulation run completed.",
        "Element configuration panel.",
        "Current topology:",
        "Pathway validation pending:",
        "Topology locked. Unlock to edit nodes/edges.",
    )
    for fragment in removed_fragments:
        assert fragment not in combined_source


def test_simulation_type_selector_includes_crime_and_defaults_to_bushfires() -> None:
    path = INTERFACE_DIR / "abm_grid_design_section.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    selectors = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _streamlit_call(node, "selectbox")
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "Simulation type"
    ]

    assert len(selectors) == 1
    options_keyword = next(
        keyword for keyword in selectors[0].keywords if keyword.arg == "options"
    )
    assert isinstance(options_keyword.value, ast.List)
    assert [item.value for item in options_keyword.value.elts] == [
        "Bushfires",
        "Flooding",
        "Crime",
    ]
