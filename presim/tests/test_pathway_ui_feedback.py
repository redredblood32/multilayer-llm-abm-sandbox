from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.pathway_builder import ui_feedback  # noqa: E402


READY_ARGUMENTS = {
    "project_ready": True,
    "generation_model_ready": True,
    "embedding_ready": True,
    "similarity_model_ready": True,
    "population_ready": True,
    "canonical_manifest_ready": True,
    "coverage_ready": True,
    "thresholds_valid": True,
}

BLOCKERS = (
    ("project_ready", "open a project"),
    ("generation_model_ready", "lock the Pathway generation model"),
    ("embedding_ready", "configure the embedding backend"),
    ("similarity_model_ready", "lock the similarity review model"),
    ("population_ready", "load a profile population"),
    ("canonical_manifest_ready", "use a canonical Profile Builder manifest"),
    ("coverage_ready", "configure every detected agent type"),
    ("thresholds_valid", "correct the similarity thresholds"),
)


def test_run_readiness_ready_state() -> None:
    status = ui_feedback.pathway_run_readiness_status(**READY_ARGUMENTS)

    assert status.ready is True
    assert status.label == "Ready to run"
    assert status.color == "green"
    assert status.icon == ":material/check_circle:"


@pytest.mark.parametrize(("argument", "detail"), BLOCKERS)
def test_run_readiness_reports_each_blocker(argument: str, detail: str) -> None:
    arguments = dict(READY_ARGUMENTS)
    arguments[argument] = False

    status = ui_feedback.pathway_run_readiness_status(**arguments)

    assert status.ready is False
    assert status.label == "Run blocked"
    assert status.color == "orange"
    assert detail in status.detail


def test_run_readiness_blocker_order_is_deterministic() -> None:
    status = ui_feedback.pathway_run_readiness_status(
        **{key: False for key in READY_ARGUMENTS}
    )

    positions = [status.detail.index(detail) for _, detail in BLOCKERS]
    assert positions == sorted(positions)


def test_status_badge_renders_optional_caption() -> None:
    status = ui_feedback.PathwayStatus(
        "Ready", "green", ":material/check_circle:", "Configuration loaded."
    )
    with (
        mock.patch.object(ui_feedback.st, "badge") as badge,
        mock.patch.object(ui_feedback.st, "caption") as caption,
    ):
        ui_feedback.render_status_badge(status)

    badge.assert_called_once_with(
        "Ready", color="green", icon=":material/check_circle:"
    )
    caption.assert_called_once_with("Configuration loaded.")


def test_success_toast_uses_two_second_duration() -> None:
    with mock.patch.object(ui_feedback.st, "toast") as toast:
        ui_feedback.show_success_toast("Key saved")

    toast.assert_called_once_with(
        "Key saved", icon=":material/check_circle:", duration=2
    )


def test_terminal_copy_has_distinct_safe_outcomes() -> None:
    success = ui_feedback.pathway_terminal_copy(
        has_error=False,
        complete=True,
        status_text="Outputs saved.",
    )
    cancelled = ui_feedback.pathway_terminal_copy(
        has_error=False,
        cancelled=True,
        status_text="Stopped at the latest checkpoint.",
    )
    execution = ui_feedback.pathway_terminal_copy(
        has_error=True,
        failure_kind="execution",
        status_text="sensitive exception details",
    )
    publication = ui_feedback.pathway_terminal_copy(
        has_error=True,
        failure_kind="publication",
        status_text="sensitive exception details",
    )

    assert success is not None and success.state == "success"
    assert cancelled is not None and cancelled.state == "cancelled"
    assert execution is not None and execution.state == "error"
    assert publication is not None and publication.state == "error"
    assert execution.label != publication.label
    assert "sensitive exception details" not in execution.description
    assert "sensitive exception details" not in publication.description


@pytest.mark.parametrize(
    ("namespace", "show_concurrency"),
    (
        ("memory_pathway", True),
        ("memory_pathway_redundancy", True),
        ("memory_pathway_planner", False),
        ("memory_pathway_decomposition", False),
        ("memory_pathway_chat", False),
    ),
)
def test_llm_tabs_keep_locking_and_descriptors_without_raw_config(
    namespace: str, show_concurrency: bool,
) -> None:
    from streamlit.testing.v1 import AppTest

    descriptor = {
        "provider": "openrouter",
        "model": "z-ai/glm-5.3",
        "timeout": 120,
        "request_kwargs": {
            "reasoning_effort": "high", "temperature": 0.7,
            "max_tokens": 70000, "top_p": 0.95,
        },
        "concurrent_requests": 10 if show_concurrency else 1,
        "api_key_status": "available",
    }
    source = f'''
import copy
import streamlit as st
from unittest import mock
from pre_simulation.pathway_builder.llm import llm_config_panel_memory_pathway as panel

keys = panel._init_state({namespace!r})
if not st.session_state.get("fixture_initialized"):
    st.session_state[keys["provider_locked"]] = True
    st.session_state[keys["locked_provider"]] = "openrouter"
    st.session_state[keys["llm_locked"]] = True
    st.session_state[keys["llm_config_locked"]] = copy.deepcopy({descriptor!r})
    st.session_state[keys["llm_payload_descriptor"]] = copy.deepcopy({descriptor!r})
    st.session_state[keys["concurrent_requests"]] = {descriptor["concurrent_requests"]}
    st.session_state["provider_selectbox_" + {namespace!r}] = "OpenRouter"
    st.session_state["model_selectbox_" + {namespace!r}] = "z-ai/glm-5.3"
    st.session_state.fixture_initialized = True
with mock.patch.object(panel, "_read_provider_config", return_value={{"apikey": "offline"}}):
    st.session_state.fixture_descriptor = panel.render_llm_config_panel_memory_pathway(
        namespace={namespace!r}, show_concurrency={show_concurrency!r},
    )
'''
    app = AppTest.from_string(source).run()
    assert not app.exception
    assert not app.get("json")
    assert app.session_state.fixture_descriptor == descriptor
    assert app.selectbox(key=f"model_selectbox_{namespace}").disabled
    captions = [item.value for item in app.caption]
    assert "The LLM configuration is ready for use." not in captions
    assert "A valid key is stored for this provider." not in captions
    assert "OpenRouter is ready." not in captions

    app.button(key=f"unlock_llm_btn_{namespace}").click().run()
    assert not app.exception
    assert app.session_state.fixture_descriptor is None
    assert not app.selectbox(key=f"model_selectbox_{namespace}").disabled
    assert app.session_state[f"llm_payload_descriptor_{namespace}"] == descriptor

    app.button(key=f"lock_llm_btn_{namespace}").click().run()
    assert not app.exception
    assert app.session_state.fixture_descriptor == descriptor
    assert not app.get("json")


def test_missing_api_key_guidance_remains_visible() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string('''
from unittest import mock
from pre_simulation.pathway_builder.llm import llm_config_panel_memory_pathway as panel
with mock.patch.object(panel, "_read_provider_config", return_value={}):
    panel.render_llm_config_panel_memory_pathway(default_provider="openrouter")
''').run()
    assert not app.exception
    assert "Provide an API key to continue." in [item.value for item in app.caption]
    assert app.button(key="lock_provider_btn_memory_pathway").disabled
    assert app.button(key="lock_llm_btn_memory_pathway").disabled
