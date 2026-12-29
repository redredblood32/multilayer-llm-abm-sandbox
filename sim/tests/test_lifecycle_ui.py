from __future__ import annotations

import hashlib

from streamlit.testing.v1 import AppTest


_SIGNATURE = (
    "color:white",
    "color:red",
    "agent_type:resident",
)
_SIGNATURE_DIGEST = hashlib.sha256(
    repr(_SIGNATURE).encode("utf-8")
).hexdigest()[:16]
_EDITOR_KEY = f"lifecycle_rule_editor__{_SIGNATURE_DIGEST}"

_APP = f"""
import streamlit as st

from simulation_engine.interface_designs.lifecycle_config_section import (
    render_lifecycle_configuration_section,
)

st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("abm_design_locked", True)
st.session_state.setdefault(
    "locked_abm_payload",
    {{"dp_colors": {{"layer-1": {{"decision-1": "red"}}}}}},
)
st.session_state.setdefault(
    "agent_descriptors",
    {{"agent-1": {{"agent_type": "resident"}}}},
)
st.session_state.setdefault("lifecycle_locked", False)
st.session_state.setdefault("lifecycle_locked_payload", None)
st.session_state.setdefault(
    "lifecycle_rule_source_signature",
    {_SIGNATURE!r},
)
st.session_state.setdefault(
    "lifecycle_rule_rows",
    [
        {{
            "enabled": False,
            "agent_type": "resident",
            "color": "white",
            "action": "terminate",
            "budget": 2,
            "reason": "hidden white reason",
        }},
        {{
            "enabled": True,
            "agent_type": "resident",
            "color": "red",
            "action": "terminate",
            "budget": 3,
            "reason": "hidden red reason",
        }},
    ],
)
st.session_state.setdefault("lifecycle_lock_error", None)
st.session_state.setdefault("provider_locked", False)
st.session_state.setdefault("llm_locked", False)
st.session_state.setdefault("sim_loop_locked", False)

render_lifecycle_configuration_section()
"""


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def test_lifecycle_editor_exposes_three_columns_and_preserves_hidden_fields() -> None:
    app = AppTest.from_string(_APP).run()

    assert not app.exception
    assert list(app.dataframe[0].proto.column_order) == [
        "agent_type_label",
        "color",
        "budget",
    ]

    app.session_state[_EDITOR_KEY] = {
        "edited_rows": {1: {"budget": 7}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app = app.run()

    assert not app.exception
    rows = app.session_state["lifecycle_rule_rows"]
    assert rows[0] == {
        "enabled": False,
        "agent_type": "resident",
        "color": "white",
        "action": "terminate",
        "budget": 2,
        "reason": "hidden white reason",
    }
    assert rows[1] == {
        "enabled": True,
        "agent_type": "resident",
        "color": "red",
        "action": "terminate",
        "budget": 7,
        "reason": "hidden red reason",
    }

    app = _button(app, "Lock Lifecycle Configuration").click().run()

    assert not app.exception
    assert app.session_state["lifecycle_locked"] is True
    assert app.session_state["lifecycle_locked_payload"]["rules"] == [
        {
            "rule_id": "rule_resident_red",
            "target_element_type": "agent",
            "agent_type": "resident",
            "layer_id": None,
            "trigger_color": "red",
            "budget": 7,
            "action": "terminate",
            "reason": "hidden red reason",
        }
    ]


def test_lifecycle_unlock_ignores_upstream_llm_locks() -> None:
    app = AppTest.from_string(_APP).run()
    app = _button(app, "Lock Lifecycle Configuration").click().run()
    app.session_state["provider_locked"] = True
    app.session_state["llm_locked"] = True
    app = app.run()

    unlock = _button(app, "Unlock Lifecycle Configuration")
    assert not unlock.disabled
    app = unlock.click().run()
    assert app.session_state["lifecycle_locked"] is False


def test_lifecycle_unlock_is_independent_of_simulation_loop() -> None:
    app = AppTest.from_string(_APP).run()
    app = _button(app, "Lock Lifecycle Configuration").click().run()
    app.session_state["sim_loop_locked"] = True
    app = app.run()

    assert not _button(app, "Unlock Lifecycle Configuration").disabled


def test_lifecycle_lock_unlock_retains_values_and_visible_table() -> None:
    from copy import deepcopy

    app = AppTest.from_string(_APP).run()
    app.session_state[_EDITOR_KEY] = {
        "edited_rows": {0: {"budget": 0}, 1: {"budget": 17}},
        "added_rows": [], "deleted_rows": [],
    }
    app.run()
    expected = deepcopy(app.session_state["lifecycle_rule_rows"])
    for _ in range(3):
        _button(app, "Lock Lifecycle Configuration").click().run()
        assert not app.exception
        assert len(app.dataframe) == 1 and app.dataframe[0].proto.disabled
        assert app.dataframe[0].value["budget"].tolist() == [0, 17]
        frozen = deepcopy(app.session_state["lifecycle_locked_payload"])
        app.run()
        assert app.session_state["lifecycle_rule_rows"] == expected
        assert app.session_state["lifecycle_locked_payload"] == frozen
        _button(app, "Unlock Lifecycle Configuration").click().run()
        assert not app.exception
        assert len(app.dataframe) == 1 and not app.dataframe[0].proto.disabled
        assert app.dataframe[0].value["budget"].tolist() == [0, 17]
        assert app.session_state["lifecycle_rule_rows"] == expected
        assert app.session_state["lifecycle_rule_source_signature"] == _SIGNATURE


def test_lifecycle_locked_restore_without_draft_uses_frozen_values() -> None:
    from copy import deepcopy
    app = AppTest.from_string(_APP).run()
    _button(app, "Lock Lifecycle Configuration").click().run()
    payload = deepcopy(app.session_state["lifecycle_locked_payload"])
    payload["rules"][0]["budget"] = 23
    app.session_state["lifecycle_locked_payload"] = payload
    app.session_state["lifecycle_rule_rows"] = []
    app.session_state["lifecycle_rule_source_signature"] = None
    app.run()
    assert not app.exception
    assert app.dataframe[0].proto.disabled
    assert app.dataframe[0].value["budget"].tolist() == [23]
    assert app.session_state["lifecycle_rule_rows"] == []
    assert app.session_state["lifecycle_locked_payload"] == payload
    _button(app, "Unlock Lifecycle Configuration").click().run()
    assert not app.exception
    assert app.dataframe[0].value["budget"].tolist() == [23]
    _button(app, "Lock Lifecycle Configuration").click().run()
    assert app.session_state["lifecycle_locked_payload"] == payload
