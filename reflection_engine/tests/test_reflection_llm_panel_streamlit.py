from __future__ import annotations

from pathlib import Path
import sys
import types

from streamlit.testing.v1 import AppTest

import reflection_engine.Reflection_engine_main.llm.llm_config_panel_reflection as panel


PANEL_APP = """
import streamlit as st
import reflection_engine.Reflection_engine_main.llm.llm_config_panel_reflection as panel

panel._read_provider_config = (
    lambda provider: {"apikey": "fixture-key"}
    if provider != "ollama"
    else {"host": "http://localhost:11434"}
)
panel._write_provider_config = lambda provider, config: None

upload_parsed = st.checkbox("Fixture upload parsed", value=False)
bundle = panel.render_reflection_llm_configuration()
st.button(
    "Run selected analyses",
    disabled=not (upload_parsed and bundle["all_locked"]),
)
st.session_state["test_llm_bundle"] = bundle
"""

ROLE_TAB_LABELS = ["Response Analysis", "Theme Grouping"]


def _buttons(app: AppTest, label: str):
    return [item for item in app.button if item.label == label]


def _selectboxes(app: AppTest, label: str):
    return [item for item in app.selectbox if item.label == label]


def _numbers(app: AppTest, label: str):
    return [item for item in app.number_input if item.label == label]


def _sliders(app: AppTest, label: str):
    return [item for item in app.slider if item.label == label]


def _lock_tab(app: AppTest, index: int, *, locked_before: int) -> None:
    """Lock provider then LLM for tab ``index``.

    Fully locked tabs swap their lock buttons for unlock buttons, so the
    remaining lock buttons sit at ``index - locked_before`` in render order.
    """

    position = index - locked_before
    _buttons(app, "Confirm provider")[position].click().run()
    _buttons(app, "Save model settings")[position].click().run()


def test_reflection_role_panels_default_locking_and_reflect_gate() -> None:
    app = AppTest.from_string(PANEL_APP).run()
    assert not list(app.exception)
    assert [tab.label for tab in app.tabs] == ROLE_TAB_LABELS
    assert [item.value for item in _selectboxes(app, "Provider")] == [
        "OpenRouter",
        "OpenRouter",
    ]
    assert _buttons(app, "Run selected analyses")[0].disabled is True

    _lock_tab(app, 0, locked_before=0)
    assert not list(app.exception)
    bundle = app.session_state["test_llm_bundle"]
    assert bundle["all_locked"] is False
    assert bundle["signal_decomposition"] is not None
    assert bundle["consolidation"] is None
    assert "report" not in bundle
    assert _buttons(app, "Run selected analyses")[0].disabled is True

    _lock_tab(app, 1, locked_before=1)
    assert not list(app.exception)
    assert app.session_state["test_llm_bundle"]["all_locked"] is True
    # Upload parsing is still required after every model is locked.
    assert _buttons(app, "Run selected analyses")[0].disabled is True

    # Widget order follows tab order: decomposition, consolidation.
    assert [item.value for item in _selectboxes(app, "Model")] == [
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4-pro",
    ]
    assert [
        item.value for item in _selectboxes(app, "Reasoning effort")
    ] == ["xhigh", "xhigh"]
    assert [item.value for item in _numbers(app, "Maximum output tokens")] == [
        10000,
        10000,
    ]
    assert [item.value for item in _numbers(app, "Request timeout (seconds)")] == [
        120,
        120,
    ]
    assert [item.value for item in _sliders(app, "Temperature")] == [
        0.0,
        0.0,
    ]
    # Both role concurrency inputs are locked after model settings are saved.
    concurrency = _numbers(app, "Parallel requests")
    assert [item.value for item in concurrency] == [8, 8]
    assert [(item.min, item.max, item.disabled) for item in concurrency] == [
        (1, 30, True),
        (1, 30, True),
    ]

    app.checkbox[0].check().run()
    assert not list(app.exception)
    assert _buttons(app, "Run selected analyses")[0].disabled is False
    bundle = app.session_state["test_llm_bundle"]
    descriptor = bundle["signal_decomposition"]
    assert set(descriptor) == {
        "provider",
        "model",
        "timeout",
        "request_kwargs",
        "concurrent_requests",
        "api_key_status",
    }
    assert "report" not in bundle


def test_non_openrouter_panel_fixes_concurrency_at_one() -> None:
    app = AppTest.from_string(PANEL_APP).run()
    _selectboxes(app, "Provider")[0].set_value("OpenAI")
    app.run()
    _buttons(app, "Confirm provider")[0].click().run()
    assert not list(app.exception)

    assert not list(app.exception)
    concurrency = _numbers(app, "Parallel requests")
    assert len(concurrency) == 1
    assert concurrency[0].value == 1
    assert concurrency[0].disabled is True


def test_reset_clears_current_role_state_without_legacy_namespace_sweeping() -> None:
    app = AppTest.from_string(
        PANEL_APP
        + """
if st.button("Reset Panel State"):
    panel.reset_reflection_llm_configuration_state()
st.session_state["remaining"] = sorted(st.session_state)
"""
    ).run()
    _lock_tab(app, 0, locked_before=0)
    assert app.session_state["llm_config_locked_reflection_signal_decomposition"]
    app.session_state["llm_config_locked_reflection"] = {"stale": "legacy"}
    app.session_state["provider_selectbox_reflection"] = "OpenRouter"

    _buttons(app, "Reset Panel State")[0].click().run()
    assert not list(app.exception)
    remaining = app.session_state["remaining"]
    assert not any(
        key.endswith(
            (
                "_reflection_signal_decomposition",
                "_reflection_consolidation",
                "_reflection_report",
            )
        )
        for key in remaining
    )
    assert "llm_config_locked_reflection" in remaining
    assert "provider_selectbox_reflection" in remaining


def test_restore_round_trips_through_rendered_panel_state() -> None:
    app = AppTest.from_string(
        """
import streamlit as st
import reflection_engine.Reflection_engine_main.llm.llm_config_panel_reflection as panel
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    default_reflection_llm_configuration,
)

panel._read_provider_config = (
    lambda provider: {"apikey": "fixture-key"}
    if provider != "ollama"
    else {"host": "http://localhost:11434"}
)
panel._write_provider_config = lambda provider, config: None

if st.button("Restore Bundle"):
    normalized = panel.restore_reflection_llm_configuration_state(
        default_reflection_llm_configuration()
    )
    locked = panel.get_locked_reflection_llm_configuration()
    st.session_state["test_restore_result"] = (normalized, locked)
bundle = panel.render_reflection_llm_configuration()
st.session_state["test_llm_bundle"] = bundle
"""
    ).run()
    _buttons(app, "Restore Bundle")[0].click().run()
    assert not list(app.exception)

    normalized, locked = app.session_state["test_restore_result"]
    assert locked == normalized
    assert locked["all_locked"] is True
    bundle = app.session_state["test_llm_bundle"]
    assert bundle["all_locked"] is True
    assert bundle["signal_decomposition"] == normalized["signal_decomposition"]
    assert bundle["consolidation"] == normalized["consolidation"]
    assert "report" not in bundle


def test_reflection_landing_loads_with_standalone_disabled_reflect(
    monkeypatch,
) -> None:
    navigation_stub = types.ModuleType("navigation")
    navigation_stub.render_sidebar = lambda: None
    monkeypatch.setitem(sys.modules, "navigation", navigation_stub)
    monkeypatch.setattr(
        panel,
        "_read_provider_config",
        lambda provider: (
            {"apikey": "fixture-key"}
            if provider != "ollama"
            else {"host": "http://localhost:11434"}
        ),
    )
    monkeypatch.setattr(
        panel,
        "_write_provider_config",
        lambda provider, config: None,
    )
    landing = (
        Path(__file__).resolve().parents[1]
        / "Reflection_engine_UI"
        / "reflection_landing.py"
    )
    app = AppTest.from_file(landing, default_timeout=20).run(timeout=20)

    assert not list(app.exception)
    assert [tab.label for tab in app.tabs] == ROLE_TAB_LABELS
    assert _buttons(app, "Run selected analyses")[0].disabled is True
    assert not list(app.get("form_submit_button"))
