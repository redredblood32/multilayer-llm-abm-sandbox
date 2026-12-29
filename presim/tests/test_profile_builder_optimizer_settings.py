from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest


EXPECTED_DEFAULTS = {
    "mode": "proportion_first",
    "value_defaults": {
        "steering_tolerance": 0.03,
        "final_count_tolerance": None,
    },
    "steering": {"eta": 5.0, "kappa": 6.8, "alpha": 30.0, "beta": 1.0},
    "termination": {
        "epsilon_inf": 0.07,
        "epsilon_1": 0.03,
        "delta_inf": None,
        "lookback_L": 25,
        "epsilon_stall": 0.002,
        "epsilon_S": 1.0,
        "T_max": 100,
    },
    "degeneracy": {"rho_min": 0.08, "L_deg": 3, "L_reset": 15},
    "mmr": {"lambda_mmr": 0.20, "gamma_mmr": 0.50, "log_epsilon": 1e-8},
}

SAVED_PARAMETERS = {
    "mode": "strict_counts",
    "value_defaults": {
        "steering_tolerance": 0.08,
        "final_count_tolerance": 4,
    },
    "steering": {"eta": 3.2, "kappa": 8.0, "alpha": 42.0, "beta": 0.4},
    "termination": {
        "epsilon_inf": 0.12,
        "epsilon_1": 0.06,
        "delta_inf": 3,
        "lookback_L": 40,
        "epsilon_stall": 0.003,
        "epsilon_S": 1.5,
        "T_max": 600,
    },
    "degeneracy": {"rho_min": 0.15, "L_deg": 4, "L_reset": 20},
    "mmr": {"lambda_mmr": 0.25, "gamma_mmr": 2.0, "log_epsilon": 1e-6},
}

EXPECTED_LABELS = {
    "Under-representation boost (η)",
    "Over-representation penalty (κ)",
    "Steering tolerance (δ)",
    "Exploration bias (β)",
    "Steering sensitivity (α)",
    "Maximum proportion error (ε∞)",
    "Average proportion error (ε₁)",
    "Maximum sampling steps (Tmax)",
    "Stall-detection window (L)",
    "Minimum fit improvement (εstall)",
    "Minimum shortage improvement (εS)",
    "Minimum effective-sample ratio (ρmin)",
    "Low-ratio detection window (Ldeg)",
    "Recovery duration (Lreset)",
    "Relevance–diversity balance (λMMR)",
    "Population-balance penalty (γMMR)",
    "Log safety constant (ε)",
}


def settings_app(*, initial_state=None, saved_parameters=None):
    """Exercise the real panel/callbacks without projects, providers, or workers."""
    source = f'''
import copy
import streamlit as st
from pre_simulation.profile_builder import ui

ui.ensure_profile_ui_session_state()
if not st.session_state.get("fixture_initialized"):
    for key, value in {initial_state or {}!r}.items():
        st.session_state[key] = copy.deepcopy(value)
    st.session_state.profile_orders = [{{
        "order_id": "O1",
        "agent_type": "Resident",
        "requirements": {{
            "optimizer_input": {{
                "population": {{"N": 100, "variables": [{{
                    "variable": "age",
                    "values": [
                        {{"value": "younger", "proportion": 0.5}},
                        {{"value": "older", "proportion": 0.5}},
                    ],
                }}]}},
                "parameters": {saved_parameters or SAVED_PARAMETERS!r},
            }},
            "confirmed_pruning_rules": [],
            "viability_contract": {{}},
            "rule_review_contract": {{}},
            "builder_contract": {{}},
        }},
    }}]
    st.session_state.fixture_initialized = True

st.button("Load saved configuration", key="fixture_load", on_click=ui._hydrate_profile_order, args=("O1",))
parameters = ui._build_parameter_payload_panel(
    disabled=bool(st.session_state.optimizer_locked),
    mode=ui._hidden_optimizer_mode(),
)
st.session_state.fixture_payload = copy.deepcopy(parameters)
raw_input = {{
    "population": {{"N": 100, "variables": [{{
        "variable": "age", "values": [
            {{"value": "younger", "proportion": 0.5}},
            {{"value": "older", "proportion": 0.5}},
        ],
    }}]}},
    "parameters": parameters,
}}
st.button("Lock settings", key="fixture_lock", on_click=ui._lock_optimizer_setup, args=(raw_input,))
st.button("Unlock settings", key="fixture_unlock", on_click=ui._unlock_optimizer_setup)
'''
    app = AppTest.from_string(source, default_timeout=30).run()
    assert not app.exception
    return app


def parameter_widgets(app):
    return [*app.slider, *app.number_input]


def assert_payload(actual, expected):
    assert actual.keys() == expected.keys()
    assert actual["mode"] == expected["mode"]
    for section in expected.keys() - {"mode"}:
        assert actual[section] == pytest.approx(expected[section])


def test_all_seventeen_controls_are_visible_with_unchanged_defaults():
    app = settings_app()
    widgets = parameter_widgets(app)
    assert len(widgets) == 17
    assert {widget.label for widget in widgets} == EXPECTED_LABELS
    assert all(not widget.disabled for widget in widgets)
    assert not app.toggle
    assert not any("δ∞" in widget.label for widget in widgets)
    assert any("Stage 1" in item.value for item in app.markdown)
    assert any("Stage 2" in item.value for item in app.markdown)
    assert_payload(app.session_state.fixture_payload, EXPECTED_DEFAULTS)


def test_edits_survive_rerender_and_all_mmr_parameters_reach_payload():
    app = settings_app()
    app.slider(key="optimizer_eta").set_value(4.2)
    app.slider(key="optimizer_lambda_mmr").set_value(0.3)
    app.slider(key="optimizer_gamma_mmr").set_value(2.5)
    app.number_input(key="optimizer_log_epsilon").set_value(1e-6)
    app.number_input(key="optimizer_epsilon_stall").set_value(0.004)
    app.run()
    app.run()
    assert not app.exception
    assert app.slider(key="optimizer_eta").value == pytest.approx(4.2)
    assert app.number_input(key="optimizer_epsilon_stall").value == pytest.approx(0.004)
    assert app.session_state.fixture_payload["mmr"] == pytest.approx({
        "lambda_mmr": 0.3,
        "gamma_mmr": 2.5,
        "log_epsilon": 1e-6,
    })


def test_lock_disables_all_controls_and_unlock_preserves_edited_values():
    app = settings_app()
    app.slider(key="optimizer_beta").set_value(0.45).run()
    app.slider(key="optimizer_lambda_mmr").set_value(0.35).run()
    app.button(key="fixture_lock").click().run()
    assert not app.exception
    assert app.session_state.optimizer_validation_errors == []
    assert app.session_state.optimizer_locked is True
    assert len(parameter_widgets(app)) == 17
    assert all(widget.disabled for widget in parameter_widgets(app))
    assert app.session_state.optimizer_locked_config.steering.beta == pytest.approx(0.45)
    assert app.session_state.optimizer_locked_config.mmr.lambda_mmr == pytest.approx(0.35)
    app.button(key="fixture_unlock").click().run()
    assert not app.exception
    assert app.session_state.optimizer_locked is False
    assert all(not widget.disabled for widget in parameter_widgets(app))
    assert app.slider(key="optimizer_beta").value == pytest.approx(0.45)
    assert app.slider(key="optimizer_lambda_mmr").value == pytest.approx(0.35)


def test_loading_saved_configuration_replaces_visible_and_stale_advanced_values():
    app = settings_app(initial_state={
        "optimizer_advanced_widget_optimizer_alpha": 99.0,
        "optimizer_advanced_widget_optimizer_lambda_mmr": 0.95,
        "optimizer_advanced_widget_optimizer_log_epsilon": 0.01,
    })
    app.slider(key="optimizer_alpha").set_value(90.0).run()
    app.slider(key="optimizer_lambda_mmr").set_value(0.9).run()
    app.button(key="fixture_load").click().run()
    assert not app.exception
    assert app.session_state.profile_order_error is None
    assert app.session_state.profile_order_editing_id == "O1"
    assert all(widget.disabled for widget in parameter_widgets(app))
    assert_payload(app.session_state.fixture_payload, SAVED_PARAMETERS)
    app.button(key="fixture_unlock").click().run()
    assert not app.exception
    assert_payload(app.session_state.fixture_payload, SAVED_PARAMETERS)
    app.button(key="fixture_lock").click().run()
    assert not app.exception
    config = app.session_state.optimizer_locked_config
    assert config.mode == "strict_counts"
    assert config.termination.delta_inf == 3
    assert config.population.variables[0].values[0].final_count_tolerance == 4
    assert config.mmr.lambda_mmr == pytest.approx(0.25)


def test_proportion_first_payload_ignores_stale_hidden_count_thresholds():
    app = settings_app(initial_state={
        "optimizer_mode": "proportion_first",
        "optimizer_delta_inf": 7,
        "optimizer_default_final_count_tolerance": 9,
    })
    payload = app.session_state.fixture_payload
    assert payload["termination"]["delta_inf"] is None
    assert payload["value_defaults"]["final_count_tolerance"] is None
    app.button(key="fixture_lock").click().run()
    assert not app.exception
    assert app.session_state.optimizer_locked_config.termination.delta_inf is None
    assert not app.session_state.optimizer_validation_errors


def test_panel_still_uses_backend_validation_for_invalid_log_constant():
    app = settings_app()
    app.number_input(key="optimizer_log_epsilon").set_value(0.0).run()
    app.button(key="fixture_lock").click().run()
    assert not app.exception
    assert app.session_state.optimizer_locked is False
    assert any("log_epsilon" in message for message in app.session_state.optimizer_validation_errors)
