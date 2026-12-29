from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

import psutil
import pytest

from tests.fragment_app_test import FragmentAppTest as AppTest

from simulation_engine.llm.llm_config_panel_sim_engine import (
    AGENT_NAMESPACES,
    GENERATOR_ROLE_NAMESPACES,
    SHARED_PROVIDER_NAMESPACE,
    _key,
)
from simulation_engine.shared.pre_simulation_project_reader import (
    PROJECT_ROOT_ENV,
)
from tests.llm_lock_steps import lock_llm_configuration
from tests.test_abm_fragment_data_flow_parity import canonical_abm_snapshot
from tests.test_lifecycle_exposure_fragment_parity import (
    canonical_lifecycle_exposure_snapshot,
)
from tests.test_llm_fragment_data_flow_parity import canonical_llm_snapshot
from tests.test_pre_simulation_project_reader import _make_project
from tests.test_sim_loop_fragment_data_flow_parity import (
    canonical_sim_loop_snapshot,
)
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot


ROOT = Path(__file__).resolve().parents[1]
INTERFACE = (
    ROOT
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


@pytest.fixture(autouse=True)
def isolated_ui_provider_store(tmp_path, monkeypatch):
    from simulation_engine.llm import llm_config_panel_sim_engine as panel
    store = tmp_path / 'provider_configs'
    store.mkdir()
    monkeypatch.setattr(panel, 'CONFIG_DIR', store)


def _headers(app: AppTest) -> set[str]:
    return {str(item.value) for item in app.header}


def _subheaders(app: AppTest) -> set[str]:
    return {str(item.value) for item in app.subheader}


def _button_with_label(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _button_starting_with(app: AppTest, prefix: str):
    return next(button for button in app.button if button.label.startswith(prefix))


def _make_ready_project(temp_root: Path) -> None:
    _make_project(
        temp_root / "projects",
        1,
        standalone_nodes=[
            {
                "element_id": "agent-1",
                "element_type": "agent",
                "agent_type": "fixture",
                "label": "Fixture Agent",
                "profile": {"age": 30},
                "pathways": [],
                "agent_prompt_design": {
                    "schema_version": "simulation_agent_prompt_design.v3",
                    "task_planner_instructions": "Plan the authored task.",
                    "responder_instructions": "Answer using the evidence.",
                    "authored_task": "Assess the current state.",
                    "authored_items": [
                        {
                            "item_id": "A1",
                            "kind": "question",
                            "text": "What is the current state?",
                            "authored_subitem_ordinal": 1,
                            "outcome_contract": {
                                "mode": "open_response",
                                "options": [
                                    {
                                        "key": "OPEN_RESPONSE",
                                        "label": "Open response",
                                    }
                                ],
                            },
                        }
                    ],
                },
            }
        ],
        publication_agent_count=1,
    )


def _advance_to_ready_run_configuration(app: AppTest) -> AppTest:
    app.selectbox(key="project_network_selector").select("1").run(timeout=30)
    app.button(key="load_project_network_btn").click().run(timeout=30)
    _button_with_label(app, "Lock").click().run(timeout=30)
    lock_llm_configuration(app)
    _button_with_label(app, "Lock grid size").click().run(timeout=30)
    next(
        button
        for button in app.button
        if str(button.key).startswith("abm_spawn_save_layer_")
    ).click().run(timeout=30)
    app.button(key="abm_spawn_lock_btn").click().run(timeout=30)
    next(
        button
        for button in app.button
        if str(button.key).startswith("save_button_")
    ).click().run(timeout=30)
    app.button(key="lock_abm_design_btn").click().run(timeout=30)
    app.button(key="lock_lifecycle_configuration_btn").click().run(timeout=30)
    app.button(key="lock_exposure_design_btn").click().run(timeout=30)
    app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)
    app.button(key="lock_sim_loop_btn").click().run(timeout=30)
    return app


def _canonical_configuration_snapshot(app: AppTest) -> dict[str, object]:
    topology_state = deepcopy(
        app.session_state["interface_plotly_topology_state"]
    )
    return {
        "topology": canonical_toolbox_snapshot(topology_state),
        "llm": canonical_llm_snapshot(app.session_state),
        "abm": canonical_abm_snapshot(app.session_state),
        "lifecycle_exposure": canonical_lifecycle_exposure_snapshot(
            app.session_state
        ),
        "sim_loop": canonical_sim_loop_snapshot(app.session_state),
    }


@pytest.fixture
def fresh_preview_modules():
    """Register the real response preview inside this AppTest's runtime.

    The two modules bind the component at import time. An earlier AppTest may
    have imported them with its own registry, which this app cannot use.
    """
    import shared_ui
    import simulation_engine.interface_designs as designs

    saved = []
    try:
        for package, name in ((designs, "response_preview_panel"), (shared_ui, "response_preview")):
            key = f"{package.__name__}.{name}"
            saved.append((package, name, key, sys.modules.pop(key, None), vars(package).pop(name, None)))
        yield
    finally:
        for package, name, key, module, attribute in reversed(saved):
            sys.modules.pop(key, None)
            vars(package).pop(name, None)
            if module is not None:
                sys.modules[key] = module
            if attribute is not None:
                setattr(package, name, attribute)


@pytest.mark.usefixtures("fresh_preview_modules")
def test_active_run_stays_below_complete_configuration_without_data_changes() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        _make_ready_project(temp_root)
        environment = {
            PROJECT_ROOT_ENV: str(temp_root / "projects"),
            "SIMULATION_ARTIFACT_RUNTIME_ROOT": str(
                temp_root / "runtime_data"
            ),
            "MPLCONFIGDIR": str(temp_root / "matplotlib"),
        }
        with patch.dict(os.environ, environment):
            app = AppTest.from_file(str(INTERFACE), default_timeout=30)
            app.session_state["_simulation_dashboard_layout_override"] = "Original"
            app = app.run(timeout=30)
            _advance_to_ready_run_configuration(app)
            before = _canonical_configuration_snapshot(app)

            missing_pid = 2_147_483_647
            with patch(
                "simulation_engine.headless.api.launch_simulation_worker",
                return_value=SimpleNamespace(pid=missing_pid),
            ), patch(
                "simulation_engine.headless.api.psutil.Process",
                side_effect=psutil.NoSuchProcess(missing_pid),
            ):
                app.button(key="run_simulation_btn").click().run(timeout=30)

            after = _canonical_configuration_snapshot(app)
            assert after == before
            assert app.session_state["simulation_headless_project_active"] is True
            assert app.button(key="run_simulation_btn").disabled
            assert app.button(key="unlock_sim_loop_btn").disabled
            assert _button_with_label(app, "Rename project").disabled
            assert _button_with_label(app, "Delete project").disabled
            assert [button.label for button in app.button].count(
                "Cancel Simulation"
            ) == 1
            labels = [button.label for button in app.button]
            assert labels.index("Run Simulation") < labels.index(
                "Cancel Simulation"
            )
            assert {
                "LLM Configuration",
                "ABM Design",
                "Lifecycle Configuration",
                "Exposure Design",
            }.issubset(_headers(app))
            assert {
                "Simulation Loop Configuration",
                "Run Simulation",
            }.issubset(_subheaders(app))
            markdown = "\n".join(str(item.value) for item in app.markdown)
            assert "Preparing simulation" in markdown
            assert "Active Simulation run" not in markdown
            assert "Run active · progress shown below" not in markdown
            assert list(app.exception) == []


def test_complete_forward_reveal_abm_reverse_order_and_independent_model_unlock() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        _make_ready_project(temp_root)
        environment = {
            PROJECT_ROOT_ENV: str(temp_root / "projects"),
            "SIMULATION_ARTIFACT_RUNTIME_ROOT": str(
                temp_root / "runtime_data"
            ),
            "MPLCONFIGDIR": str(temp_root / "matplotlib"),
        }
        with patch.dict(os.environ, environment):
            app = AppTest.from_file(str(INTERFACE), default_timeout=30)
            app.session_state["_simulation_dashboard_layout_override"] = "Original"
            app = app.run(timeout=30)
            app.selectbox(key="project_network_selector").select("1").run(
                timeout=30
            )
            app.button(key="load_project_network_btn").click().run(timeout=30)

            assert "LLM Configuration" not in _headers(app)
            _button_with_label(app, "Lock").click().run(timeout=30)
            assert "LLM Configuration" in _headers(app)
            assert "ABM Design" not in _headers(app)

            lock_llm_configuration(app)
            assert "ABM Design" in _headers(app)
            assert "Lifecycle Configuration" not in _headers(app)
            assert "Exposure Design" not in _headers(app)

            _button_with_label(app, "Lock grid size").click().run(timeout=30)
            next(
                button
                for button in app.button
                if str(button.key).startswith("abm_spawn_save_layer_")
            ).click().run(timeout=30)
            app.button(key="abm_spawn_lock_btn").click().run(timeout=30)
            next(
                button
                for button in app.button
                if str(button.key).startswith("save_button_")
            ).click().run(timeout=30)
            app.button(key="lock_abm_design_btn").click().run(timeout=30)

            assert "Lifecycle Configuration" in _headers(app)
            assert "Exposure Design" in _headers(app)
            assert "Simulation Loop Configuration" in _subheaders(app)

            app.button(key="lock_lifecycle_configuration_btn").click().run(
                timeout=30
            )
            app.button(key="lock_exposure_design_btn").click().run(timeout=30)
            assert "Simulation Loop Configuration" in _subheaders(app)

            app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)
            assert not app.button(key="lock_sim_loop_btn").disabled
            app.button(key="lock_sim_loop_btn").click().run(timeout=30)
            assert any(button.label == "Run Simulation" for button in app.button)

            assert not app.button(key="unlock_lifecycle_configuration_btn").disabled
            assert not app.button(key="unlock_exposure_design_btn").disabled
            assert app.button(key="unlock_abm_design_btn").disabled
            assert _button_starting_with(app, "Unlock grid size").disabled
            assert _button_with_label(app, "Unlock").disabled
            assert not app.button(key='preview_llm_unlock_agent').disabled

            app.button(key="unlock_sim_loop_btn").click().run(timeout=30)
            assert not app.button(
                key="unlock_lifecycle_configuration_btn"
            ).disabled
            assert not app.button(key="unlock_exposure_design_btn").disabled

            app.button(key="unlock_exposure_design_btn").click().run(timeout=30)
            app.button(key="unlock_lifecycle_configuration_btn").click().run(
                timeout=30
            )
            assert not app.button(key="unlock_abm_design_btn").disabled
            app.button(key="unlock_abm_design_btn").click().run(timeout=30)

            assert not app.button(key="abm_spawn_unlock_btn").disabled
            app.button(key="abm_spawn_unlock_btn").click().run(timeout=30)
            grid_unlock = _button_starting_with(app, "Unlock grid size")
            assert not grid_unlock.disabled
            grid_unlock.click().run(timeout=30)
            assert app.session_state["llm_locked"] is True
            assert app.session_state["provider_locked"] is True

            app.button(key='preview_llm_unlock_agent').click().run(timeout=30)
            assert not app.session_state['llm_locked']
            assert not app.session_state['provider_locked']
            network_unlock = _button_with_label(app, "Unlock")
            assert not network_unlock.disabled
            network_unlock.click().run(timeout=30)
            assert app.session_state["is_network_locked"] is False
