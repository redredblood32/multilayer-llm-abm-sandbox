from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[2]
LIFECYCLE_SOURCE = (
    ROOT
    / "sim"
    / "simulation_engine"
    / "interface_designs"
    / "lifecycle_config_section.py"
)
EXPOSURE_SOURCE = LIFECYCLE_SOURCE.with_name("exposure_ui.py")
INTERFACE_SOURCE = LIFECYCLE_SOURCE.with_name("interface_v0.0004_1.py")
HARNESS = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "lifecycle_exposure_fragment_harness.py"
)
SOURCE_SIGNATURE = (
    "color:white",
    "color:red",
    "agent_type:resident",
    "agent_type:responder",
)
SOURCE_DIGEST = hashlib.sha256(
    repr(SOURCE_SIGNATURE).encode("utf-8")
).hexdigest()[:16]
EDITOR_KEY = f"lifecycle_rule_editor__{SOURCE_DIGEST}"


def _session_value(session_state: Any, key: str, default: Any = None) -> Any:
    try:
        return session_state[key]
    except KeyError:
        return default


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def canonical_lifecycle_exposure_snapshot(
    session_state: Any,
) -> dict[str, Any]:
    """Return the canonical policy, source, and downstream handoff state."""

    return _json_safe(
        {
            "lifecycle": {
                "locked": bool(
                    _session_value(session_state, "lifecycle_locked", False)
                ),
                "rows": deepcopy(
                    _session_value(session_state, "lifecycle_rule_rows", [])
                ),
                "source_signature": deepcopy(
                    _session_value(
                        session_state,
                        "lifecycle_rule_source_signature",
                    )
                ),
                "payload": deepcopy(
                    _session_value(
                        session_state,
                        "lifecycle_locked_payload",
                    )
                ),
                "error": _session_value(
                    session_state,
                    "lifecycle_lock_error",
                ),
            },
            "exposure": {
                "locked": bool(
                    _session_value(session_state, "exposure_locked", False)
                ),
                "selected_owner": _session_value(
                    session_state,
                    "exposure_selected_owner_type",
                ),
                "selections": deepcopy(
                    _session_value(
                        session_state,
                        "exposure_policy_selections",
                        {},
                    )
                ),
                "payload": deepcopy(
                    _session_value(
                        session_state,
                        "exposure_locked_payload",
                    )
                ),
                "compilation": deepcopy(
                    _session_value(session_state, "exposure_compilation")
                ),
                "source_signature": _session_value(
                    session_state,
                    "exposure_source_signature",
                ),
                "error": _session_value(
                    session_state,
                    "exposure_lock_error",
                ),
            },
            "sources": {
                "locked_abm_payload": deepcopy(
                    _session_value(session_state, "locked_abm_payload")
                ),
                "agents": deepcopy(
                    _session_value(session_state, "agent_descriptors", {})
                ),
                "generators": deepcopy(
                    _session_value(session_state, "generator_descriptors", {})
                ),
                "signaling": deepcopy(
                    _session_value(session_state, "signaling_payload_batch", [])
                ),
            },
            "downstream": {
                "sim_loop_locked": bool(
                    _session_value(session_state, "sim_loop_locked", False)
                ),
                "locked_execution_plan": deepcopy(
                    _session_value(session_state, "locked_execution_plan")
                ),
                "locked_conditional_execution": deepcopy(
                    _session_value(session_state, "locked_conditional_execution")
                ),
            },
        }
    )


def _fresh_app() -> AppTest:
    return AppTest.from_file(str(HARNESS), default_timeout=30).run(timeout=30)


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _multiselect(app: AppTest, label: str):
    return next(widget for widget in app.multiselect if widget.label == label)


def test_current_lifecycle_draft_and_lock_outcomes_baseline() -> None:
    app = _fresh_app()
    before = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert before["lifecycle"]["source_signature"] == list(SOURCE_SIGNATURE)
    assert len(before["lifecycle"]["rows"]) == 4

    app.session_state[EDITOR_KEY] = {
        "edited_rows": {1: {"budget": 7}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app = app.run(timeout=30)
    staged = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert staged["lifecycle"]["rows"][1]["budget"] == 7
    assert staged["lifecycle"]["payload"] is None
    assert staged["exposure"] == before["exposure"]
    assert staged["sources"] == before["sources"]
    assert staged["downstream"] == before["downstream"]

    app = _button(app, "Lock Lifecycle Configuration").click().run(
        timeout=30
    )
    locked = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert locked["lifecycle"]["locked"] is True
    rules = locked["lifecycle"]["payload"]["rules"]
    resident_red = next(
        rule
        for rule in rules
        if rule["agent_type"] == "resident"
        and rule["trigger_color"] == "red"
    )
    assert resident_red["rule_id"] == "rule_resident_red"
    assert resident_red["budget"] == 7
    assert locked["exposure"] == before["exposure"]


def test_current_exposure_draft_owner_and_lock_outcomes_baseline() -> None:
    app = _fresh_app()
    before = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert app.selectbox(key="exposure_owner_type_selector").value == "resident"

    app = _multiselect(app, "Agent type: responder").set_value(["age"]).run(
        timeout=30
    )
    staged = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert staged["exposure"]["selections"]["resident"][
        "agent_type:responder"
    ] == ["age"]
    assert staged["exposure"]["payload"] is None
    assert staged["exposure"]["compilation"] is None
    assert staged["lifecycle"] == before["lifecycle"]

    app = app.selectbox(key="exposure_owner_type_selector").set_value(
        "responder"
    ).run(timeout=30)
    switched = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert switched["exposure"]["selected_owner"] == "responder"
    assert switched["exposure"]["selections"]["resident"][
        "agent_type:responder"
    ] == ["age"]

    app = app.selectbox(key="exposure_owner_type_selector").set_value(
        "resident"
    ).run(timeout=30)
    app = _button(app, "Lock Exposure Design").click().run(timeout=30)
    locked = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert locked["exposure"]["locked"] is True
    policies = locked["exposure"]["payload"]["policies"]
    policy = next(
        value
        for value in policies
        if value["owner_agent_type"] == "resident"
        and value["viewer"] == {
            "kind": "agent_type",
            "ref": "responder",
        }
    )
    assert policy["fields"] == ["age"]
    assert locked["exposure"]["compilation"]["exposure_entries"]
    assert locked["lifecycle"] == before["lifecycle"]


def test_current_sibling_drafts_survive_commit_barriers_baseline() -> None:
    app = _fresh_app()
    app.session_state[EDITOR_KEY] = {
        "edited_rows": {1: {"budget": 9}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app = app.run(timeout=30)
    app = _multiselect(app, "Agent type: responder").set_value(["age"]).run(
        timeout=30
    )
    app = _button(app, "Lock Lifecycle Configuration").click().run(
        timeout=30
    )
    after_lifecycle_lock = canonical_lifecycle_exposure_snapshot(
        app.session_state
    )
    assert after_lifecycle_lock["exposure"]["selections"]["resident"][
        "agent_type:responder"
    ] == ["age"]

    app = _button(app, "Lock Exposure Design").click().run(timeout=30)
    both_locked = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert both_locked["lifecycle"]["locked"] is True
    assert both_locked["exposure"]["locked"] is True
    assert any(
        success.value == "Simulation Loop available" for success in app.success
    )

    app = _button(app, "Unlock Lifecycle Configuration").click().run(
        timeout=30
    )
    after_unlock = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert after_unlock["lifecycle"]["locked"] is False
    assert after_unlock["exposure"]["locked"] is True
    assert after_unlock["exposure"]["selections"]["resident"][
        "agent_type:responder"
    ] == ["age"]
    assert not any(
        success.value == "Simulation Loop available" for success in app.success
    )


def test_invalid_lifecycle_lock_is_rejected_without_canonical_mutation() -> None:
    app = _fresh_app()
    rows = deepcopy(app.session_state["lifecycle_rule_rows"])
    rows[1]["budget"] = -1
    app.session_state["lifecycle_rule_rows"] = rows
    app.session_state[EDITOR_KEY] = {
        "edited_rows": {},
        "added_rows": [],
        "deleted_rows": [],
    }
    app = _button(app, "Lock Lifecycle Configuration").click().run(
        timeout=30
    )

    snapshot = canonical_lifecycle_exposure_snapshot(app.session_state)
    assert snapshot["lifecycle"]["locked"] is False
    assert snapshot["lifecycle"]["payload"] is None
    assert "budget" in snapshot["lifecycle"]["error"].casefold()
    assert snapshot["exposure"]["locked"] is False


def test_policy_unlocks_independent_of_loop_but_blocked_by_active_run() -> None:
    app = _fresh_app()
    app = _button(app, "Lock Lifecycle Configuration").click().run(
        timeout=30
    )
    app = _button(app, "Lock Exposure Design").click().run(timeout=30)
    app.session_state["sim_loop_locked"] = True
    app = app.run(timeout=30)

    assert not _button(app, "Unlock Lifecycle Configuration").disabled
    assert not _button(app, "Unlock Exposure Design").disabled
    app.session_state["simulation_headless_project_active"] = True
    app.run(timeout=30)
    assert not app.exception
    assert {"Unlock Lifecycle Configuration", "Unlock Exposure Design"}.isdisjoint(
        button.label for button in app.button
    )
    assert app.session_state["exposure_locked"] and app.session_state["lifecycle_locked"]


def _function_node(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _has_fragment_decorator(node: ast.FunctionDef) -> bool:
    return any(
        isinstance(decorator, ast.Attribute)
        and isinstance(decorator.value, ast.Name)
        and decorator.value.id == "st"
        and decorator.attr == "fragment"
        for decorator in node.decorator_list
    )


def test_fragment_structure_layout_and_commit_contract() -> None:
    lifecycle_source = LIFECYCLE_SOURCE.read_text(encoding="utf-8")
    lifecycle_module = ast.parse(lifecycle_source)
    lifecycle_renderer = _function_node(
        lifecycle_module,
        "_render_lifecycle_configuration_section",
    )
    assert _has_fragment_decorator(lifecycle_renderer)
    lifecycle_render_source = ast.get_source_segment(
        lifecycle_source,
        lifecycle_renderer,
    ) or ""
    assert lifecycle_render_source.count("request_configuration_refresh(configuration_fragment_key)") == 2
    assert "@st.cache_data" not in lifecycle_source
    assert "@st.cache_resource" not in lifecycle_source
    assert "st.form(" not in lifecycle_source

    exposure_source = EXPOSURE_SOURCE.read_text(encoding="utf-8")
    exposure_module = ast.parse(exposure_source)
    exposure_renderer = _function_node(
        exposure_module,
        "render_exposure_design_section",
    )
    assert _has_fragment_decorator(exposure_renderer)
    exposure_render_source = ast.get_source_segment(
        exposure_source,
        exposure_renderer,
    ) or ""
    assert exposure_render_source.count("request_configuration_refresh(configuration_fragment_key)") == 4
    assert "@st.cache_data" not in exposure_source
    assert "@st.cache_resource" not in exposure_source
    assert "st.form(" not in exposure_source

    interface_source = INTERFACE_SOURCE.read_text(encoding="utf-8")
    assert 'key="lifecycle_exposure_workspace"' in interface_source
    assert "st.columns(\n                        [1, 1],\n                        gap=\"large\"," in interface_source
    assert "@st.fragment\ndef _render_lifecycle_exposure_workspace" not in interface_source
    assert ".st-key-lifecycle_exposure_workspace" in interface_source
