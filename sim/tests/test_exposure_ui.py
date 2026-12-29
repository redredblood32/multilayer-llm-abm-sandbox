from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import exposure_ui
from simulation_engine.runtime.exposure_backend import (
    ExposureValidationError,
    element_identity_key,
    index_exposure_entries,
)


_APP = """
import streamlit as st

from simulation_engine.interface_designs.exposure_ui import (
    export_exposure_design_state,
    render_exposure_design_section,
    reset_exposure_design_state,
    restore_exposure_design_state,
)

st.session_state.setdefault(
    "agent_descriptors",
    {
        "agent-1": {
            "id": "agent-1",
            "agent_type": "responder",
            "profile": {"age": 35, "rank": "captain"},
        },
        "agent-2": {
            "id": "agent-2",
            "agent_type": "resident",
            "profile": {"age": 72, "gender": "woman"},
        },
    },
)
st.session_state.setdefault(
    "generator_descriptors",
    {"government-1": {"id": "government-1"}},
)
st.session_state.setdefault(
    "signaling_payload_batch",
    [
        {
            "layer_id": 1,
            "element_id": "agent-1",
            "element": "agent-1",
            "element_type": "Agent",
            "task_type": "ADD",
            "element_connections": [
                {
                    "element_id": "agent-2",
                    "element": "agent-2",
                    "element_type": "Agent",
                }
            ],
        },
        {
            "layer_id": 1,
            "element_id": "government-1",
            "element": "government-1",
            "element_type": "Generator",
            "task_type": "ADD",
            "element_connections": [
                {
                    "element_id": "agent-2",
                    "element": "agent-2",
                    "element_type": "Agent",
                }
            ],
        },
    ],
)
st.session_state.setdefault("abm_design_locked", True)
st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("provider_locked", False)
st.session_state.setdefault("llm_locked", False)
st.session_state.setdefault("sim_loop_locked", False)

render_exposure_design_section()

if st.button("Round-trip Exposure State"):
    exported = export_exposure_design_state()
    reset_exposure_design_state()
    restore_exposure_design_state(exported)
    st.session_state["exposure_round_trip_complete"] = True
"""


_TYPED_APP = """
import streamlit as st

from simulation_engine.interface_designs.exposure_ui import (
    export_exposure_design_state,
    render_exposure_design_section,
    reset_exposure_design_state,
    restore_exposure_design_state,
)

st.session_state.setdefault(
    "agent_descriptors",
    {
        "owner-int": {
            "id": 2,
            "agent_type": "account",
            "profile": {"secret": "INT-OWNER-SECRET"},
        },
        "owner-string": {
            "id": "2",
            "agent_type": "account",
            "profile": {"secret": "STRING-OWNER-SECRET"},
        },
    },
)
st.session_state.setdefault(
    "generator_descriptors",
    {
        "generator-int": {"id": 1},
        "generator-string": {"id": "1"},
    },
)
st.session_state.setdefault(
    "signaling_payload_batch",
    [
        {
            "element_id": 1,
            "element_type": "Generator",
            "element_connections": [
                {"element_id": 2, "element_type": "Agent"}
            ],
        },
        {
            "element_id": "1",
            "element_type": "Generator",
            "element_connections": [
                {"element_id": 2, "element_type": "Agent"}
            ],
        },
    ],
)
st.session_state.setdefault("abm_design_locked", True)
st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("provider_locked", False)
st.session_state.setdefault("llm_locked", False)
st.session_state.setdefault("sim_loop_locked", False)

render_exposure_design_section()

if st.button("Round-trip Typed Exposure State"):
    exported = export_exposure_design_state()
    reset_exposure_design_state()
    restore_exposure_design_state(exported)
    st.session_state["typed_exposure_round_trip_complete"] = True
"""


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _multiselect(app: AppTest, label: str):
    return next(widget for widget in app.multiselect if widget.label == label)


def test_reserved_field_lock_preserves_selections_and_toasts_only_on_action():
    app = AppTest.from_string(_APP.replace(
        '"profile": {"age": 72, "gender": "woman"}',
        '"profile": {"age": 72, "gender": "woman", "narrative": "Private field"}',
    )).run()
    _multiselect(app, "Agent type: responder").set_value(["age", "narrative"])
    app = _button(app, "Lock Exposure Design").click().run()

    message = (
        "‘narrative’ is reserved for the element’s public description. "
        "Remove it from the exposure selection; the public narrative "
        "is already included automatically."
    )
    assert not app.exception
    assert app.session_state["exposure_locked"] is False
    assert app.session_state["exposure_compilation"] is None
    assert app.session_state["exposure_locked_payload"] is None
    assert app.session_state["exposure_lock_error"] == message
    assert _multiselect(app, "Agent type: responder").value == ["age", "narrative"]
    assert app.session_state["exposure_policy_selections"]["resident"][
        "agent_type:responder"
    ] == ["age", "narrative"]
    assert app.session_state["agent_descriptors"]["agent-2"]["profile"][
        "narrative"
    ] == "Private field"
    assert len(app.get("toast")) == 1
    assert app.get("toast")[0].value == message
    assert any(message in error.value for error in app.error)

    app = app.run()
    assert not app.exception
    assert not app.get("toast")
    assert any(message in error.value for error in app.error)
    assert _multiselect(app, "Agent type: responder").value == ["age", "narrative"]

    _multiselect(app, "Agent type: responder").set_value(["age"])
    app = _button(app, "Lock Exposure Design").click().run()
    assert not app.exception
    assert app.session_state["exposure_locked"] is True
    assert app.session_state["exposure_lock_error"] is None


@pytest.fixture
def locked_exposure_state(monkeypatch):
    class SessionState(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    state = SessionState(
        is_network_locked=True, abm_design_locked=True,
        agent_descriptors={
            "owner": {
                "id": "owner", "agent_type": "resident",
                "profile": {"age": 72, "narrative": "Private field"},
            },
        },
        generator_descriptors={"sender": {"id": "sender"}},
        signaling_payload_batch=[{
            "element_id": "sender", "element_type": "Generator",
            "element_connections": [{"element_id": "owner", "element_type": "Agent"}],
        }],
        exposure_policy_selections={"resident": {"generator_id:sender": ["age"]}},
    )
    monkeypatch.setattr(exposure_ui, "st", SimpleNamespace(session_state=state))
    exposure_ui.lock_exposure_design()
    return state


@pytest.mark.parametrize("field", ["narrative", " \tnarrative\n"])
@pytest.mark.parametrize("currently_locked", [False, True])
def test_reserved_locked_artifact_rejected_before_state_commit(
    locked_exposure_state, field, currently_locked,
):
    artifact = exposure_ui.export_exposure_design_state()
    artifact["exposure_locked_payload"]["policies"][0]["fields"] = ["age", field]
    if not currently_locked:
        exposure_ui.unlock_exposure_design()
    before = deepcopy(dict(locked_exposure_state))
    with pytest.raises(ExposureValidationError, match="‘narrative’ is reserved"):
        exposure_ui.restore_exposure_design_state(artifact)
    assert locked_exposure_state == before


@pytest.mark.parametrize("field", ["narrative", " \tnarrative\n"])
@pytest.mark.parametrize("mirror", ["exposure_locked_payload", "exposure_compilation"])
def test_cached_invalid_policy_cannot_be_retrieved_for_execution(
    locked_exposure_state, field, mirror,
):
    assert exposure_ui.get_locked_exposure_compilation()["exposure_entries"]
    payload = locked_exposure_state[mirror]
    if mirror == "exposure_compilation":
        payload = payload["locked_payload"]
    payload["policies"][0]["fields"] = ["age", field]
    before = deepcopy(dict(locked_exposure_state))
    with pytest.raises(ExposureValidationError, match="‘narrative’ is reserved"):
        exposure_ui.get_locked_exposure_compilation()
    assert locked_exposure_state == before


def test_exposure_ui_locks_per_audience_fields_and_unlocks() -> None:
    app = AppTest.from_string(_APP).run()

    assert not app.exception
    assert app.selectbox[0].value == "resident"
    assert {
        widget.label for widget in app.multiselect
    } == {
        "Agent type: responder",
        "Generator: government-1",
    }

    _multiselect(app, "Agent type: responder").set_value(["age"])
    app = _button(app, "Lock Exposure Design").click().run()

    assert not app.exception
    assert app.session_state["exposure_locked"] is True
    policies = app.session_state["exposure_locked_payload"]["policies"]
    policy_by_viewer = {
        f"{policy['viewer']['kind']}:{policy['viewer']['ref']}": policy
        for policy in policies
    }
    assert policy_by_viewer["agent_type:responder"]["fields"] == ["age"]
    assert policy_by_viewer["generator_id:government-1"]["fields"] == []

    compilation = app.session_state["exposure_compilation"]
    responder_edge = compilation["signaling_payload_batch"][0][
        "element_connections"
    ][0]
    government_edge = compilation["signaling_payload_batch"][1][
        "element_connections"
    ][0]
    assert responder_edge["target_exposure"]["values"] == {"age": 72}
    assert "target_exposure" not in government_edge

    app = _button(app, "Round-trip Exposure State").click().run()
    assert not app.exception
    assert app.session_state["exposure_round_trip_complete"] is True
    assert app.session_state["exposure_locked"] is True
    assert app.session_state["exposure_locked_payload"]["policies"] == policies

    app = _button(app, "Unlock Exposure Design").click().run()
    assert not app.exception
    assert app.session_state["exposure_locked"] is False
    assert app.session_state["exposure_policy_selections"]["resident"][
        "agent_type:responder"
    ] == ["age"]


def test_exposure_unlock_ignores_upstream_llm_locks() -> None:
    app = AppTest.from_string(_APP).run()
    app = _button(app, "Lock Exposure Design").click().run()
    app.session_state["provider_locked"] = True
    app.session_state["llm_locked"] = True
    app = app.run()

    unlock = _button(app, "Unlock Exposure Design")
    assert not unlock.disabled
    app = unlock.click().run()
    assert app.session_state["exposure_locked"] is False


def test_exposure_unlock_is_independent_of_simulation_loop() -> None:
    app = AppTest.from_string(_APP).run()
    app = _button(app, "Lock Exposure Design").click().run()
    app.session_state["sim_loop_locked"] = True
    app = app.run()

    assert not _button(app, "Unlock Exposure Design").disabled


def test_exposure_ui_invalidates_lock_when_profile_source_changes() -> None:
    app = AppTest.from_string(_APP).run()
    app = _button(app, "Lock Exposure Design").click().run()
    assert app.session_state["exposure_locked"] is True

    descriptors = dict(app.session_state["agent_descriptors"])
    descriptors["agent-2"] = {
        **dict(descriptors["agent-2"]),
        "profile": {"age": 73, "gender": "woman"},
    }
    app.session_state["agent_descriptors"] = descriptors
    app = app.run()

    assert not app.exception
    assert app.session_state["exposure_locked"] is False
    assert "changed" in app.session_state["exposure_lock_error"]


def test_exposure_ui_blocks_incomplete_restored_agent_without_crashing() -> None:
    app = AppTest.from_string(_APP).run()
    descriptors = dict(app.session_state["agent_descriptors"])
    descriptors["agent-30"] = {
        "id": "agent-30",
        "profile": {},
    }
    app.session_state["agent_descriptors"] = descriptors

    app = app.run()

    assert not app.exception
    blocker = next(
        warning.value
        for warning in app.warning
        if "Exposure Design needs updated source data" in warning.value
    )
    assert "agent-30" not in blocker
    assert "assign an Agent Type" in blocker
    assert "Unlock ABM and Network Design" in blocker
    assert all(button.label != "Lock Exposure Design" for button in app.button)


def test_exposure_ui_preserves_typed_generator_and_owner_identities() -> None:
    app = AppTest.from_string(_TYPED_APP).run()

    assert not app.exception
    assert {widget.label for widget in app.multiselect} == {
        "Generator: 1 (integer)",
        "Generator: 1 (string)",
    }

    _multiselect(app, "Generator: 1 (integer)").set_value(["secret"])
    app = _button(app, "Lock Exposure Design").click().run()

    assert not app.exception
    compilation = app.session_state["exposure_compilation"]
    assert "exposure_entries" in compilation
    assert "exposures_by_agent" not in compilation
    entries = compilation["exposure_entries"]
    assert {(type(row["owner_id"]), row["owner_id"]) for row in entries} == {
        (int, 2),
        (str, "2"),
    }
    indexed_entries = index_exposure_entries(entries)
    int_owner_exposure = next(
        iter(indexed_entries[element_identity_key(2)].values())
    )
    str_owner_exposure = next(
        iter(indexed_entries[element_identity_key("2")].values())
    )
    assert int_owner_exposure["owner_id"] == 2
    assert int_owner_exposure["values"] == {"secret": "INT-OWNER-SECRET"}
    assert str_owner_exposure["owner_id"] == "2"
    assert str_owner_exposure["values"] == {
        "secret": "STRING-OWNER-SECRET"
    }

    integer_edge = compilation["signaling_payload_batch"][0][
        "element_connections"
    ][0]
    string_edge = compilation["signaling_payload_batch"][1][
        "element_connections"
    ][0]
    assert integer_edge["target_exposure"]["owner_id"] == 2
    assert integer_edge["target_exposure"]["values"] == {
        "secret": "INT-OWNER-SECRET"
    }
    assert "target_exposure" not in string_edge

    locked_payload = app.session_state["exposure_locked_payload"]
    app = _button(app, "Round-trip Typed Exposure State").click().run()
    assert not app.exception
    assert app.session_state["typed_exposure_round_trip_complete"] is True
    assert app.session_state["exposure_locked_payload"] == locked_payload
    restored_entries = app.session_state["exposure_compilation"][
        "exposure_entries"
    ]
    assert {(type(row["owner_id"]), row["owner_id"]) for row in restored_entries} == {
        (int, 2),
        (str, "2"),
    }


def test_exposure_ui_blocks_ambiguous_legacy_generator_selection() -> None:
    app = AppTest.from_string(_TYPED_APP)
    app.session_state["exposure_policy_selections"] = {
        "account": {"generator_id:1": ["secret"]}
    }
    app = app.run()

    assert not app.exception
    warning = next(
        value.value
        for value in app.warning
        if "Exposure selections need review" in value.value
    )
    assert "reselect the typed Generator audiences" in warning
    assert all(button.label != "Lock Exposure Design" for button in app.button)


def test_locked_exposure_keeps_selectors_and_owner_inspection_without_mutation() -> None:
    app = AppTest.from_string(_APP).run()
    next(w for w in app.multiselect if w.label == "Agent type: responder").set_value(["age"]).run()
    expected = deepcopy(app.session_state["exposure_policy_selections"])
    _button(app, "Lock Exposure Design").click().run()
    assert not app.exception
    payload = deepcopy(app.session_state["exposure_locked_payload"])
    compilation = deepcopy(app.session_state["exposure_compilation"])
    assert app.multiselect and all(w.disabled for w in app.multiselect)
    assert next(w for w in app.multiselect if w.label == "Agent type: responder").value == ["age"]
    for owner in ["responder", "resident"]:
        app.selectbox(key="exposure_owner_type_selector").set_value(owner).run()
        assert not app.exception
        assert not app.selectbox(key="exposure_owner_type_selector").disabled
        assert all(w.disabled for w in app.multiselect)
        assert app.session_state["exposure_policy_selections"] == expected
        assert app.session_state["exposure_locked_payload"] == payload
        assert app.session_state["exposure_compilation"] == compilation
    _button(app, "Unlock Exposure Design").click().run()
    assert not app.exception and all(not w.disabled for w in app.multiselect)
    assert next(w for w in app.multiselect if w.label == "Agent type: responder").value == ["age"]
    _button(app, "Lock Exposure Design").click().run()
    assert app.session_state["exposure_locked_payload"] == payload


def test_restored_frozen_exposure_without_upstream_sources_remains_inspectable():
    from copy import deepcopy
    app = AppTest.from_string(_APP).run()
    app = _button(app, "Lock Exposure Design").click().run()
    frozen = deepcopy(app.session_state["exposure_locked_payload"])
    app.session_state["abm_design_locked"] = False
    app.session_state["is_network_locked"] = False
    app.session_state["agent_descriptors"] = {}
    app = app.run()
    assert not app.exception
    assert app.session_state["exposure_locked_payload"] == frozen
    assert not _button(app, "Unlock Exposure Design").disabled
    app = _button(app, "Unlock Exposure Design").click().run()
    assert not app.exception and not app.session_state["exposure_locked"]
