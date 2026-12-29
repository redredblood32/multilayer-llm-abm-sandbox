from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import Mock, patch

import pytest
from tests.fragment_app_test import FragmentAppTest as AppTest
from tests.llm_lock_steps import set_group_provider

from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.llm_config_panel_sim_engine import (
    AGENT_NAMESPACES,
    GENERATOR_ROLE_NAMESPACES,
    SHARED_PROVIDER_NAMESPACE,
    _key,
    collect_sim_engine_llm_configuration,
    publish_sim_engine_llm_configuration,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    SIM_ENGINE_AGENT_LLM_ROLES,
    SIM_ENGINE_GENERATOR_LLM_ROLES,
)


ROOT = Path(__file__).resolve().parents[2]
PANEL_SOURCE = (
    ROOT
    / "sim"
    / "simulation_engine"
    / "llm"
    / "llm_config_panel_sim_engine.py"
)
INTERFACE_SOURCE = (
    ROOT
    / "sim"
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)
HARNESS = Path(__file__).resolve().parent / "fixtures" / "llm_fragment_harness.py"


def _session_value(session_state: Any, key: str, default: Any = None) -> Any:
    try:
        return session_state[key]
    except KeyError:
        return default


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def canonical_llm_snapshot(session_state: Any) -> dict[str, Any]:
    """Return JSON-safe LLM authoring, aggregate, and downstream state."""

    role_namespaces = {
        **{
            f"generator.{role}": namespace
            for role, namespace in GENERATOR_ROLE_NAMESPACES.items()
        },
        **{
            f"agent.{role}": namespace
            for role, namespace in AGENT_NAMESPACES.items()
        },
    }
    role_state: dict[str, Any] = {}
    for label, namespace in role_namespaces.items():
        role_state[label] = {
            "provider_locked": bool(
                _session_value(
                    session_state,
                    _key("provider_locked", namespace),
                    False,
                )
            ),
            "locked_provider": _session_value(
                session_state,
                _key("locked_provider", namespace),
            ),
            "llm_locked": bool(
                _session_value(
                    session_state,
                    _key("llm_locked", namespace),
                    False,
                )
            ),
            "draft": deepcopy(
                _session_value(
                    session_state,
                    _key("llm_payload_descriptor", namespace),
                    {},
                )
            ),
            "locked": deepcopy(
                _session_value(
                    session_state,
                    _key("llm_config_locked", namespace),
                )
            ),
            "model": _session_value(
                session_state,
                _key("model_selectbox", namespace),
            ),
            "timeout": _session_value(
                session_state,
                _key("timeout", namespace),
            ),
            "concurrency": _session_value(
                session_state,
                _key("llm_concurrent_requests", namespace),
            ),
        }

    shared = SHARED_PROVIDER_NAMESPACE
    return _json_safe(
        {
            "shared_provider": {
                "selection": _session_value(
                    session_state,
                    _key("provider_selectbox", shared),
                ),
                "locked": bool(
                    _session_value(
                        session_state,
                        _key("provider_locked", shared),
                        False,
                    )
                ),
                "locked_provider": _session_value(
                    session_state,
                    _key("locked_provider", shared),
                ),
                "ollama_host": _session_value(
                    session_state,
                    _key("ollama_host", shared),
                ),
                "ollama_ok": _session_value(
                    session_state,
                    _key("ollama_connection_ok", shared),
                ),
                "ollama_message": _session_value(
                    session_state,
                    _key("ollama_connection_msg", shared),
                    "",
                ),
            },
            "roles": role_state,
            "aggregate": deepcopy(
                _session_value(
                    session_state,
                    "sim_engine_llm_configuration",
                    {},
                )
            ),
            "global": {
                "provider_locked": bool(
                    _session_value(session_state, "provider_locked", False)
                ),
                "llm_locked": bool(
                    _session_value(session_state, "llm_locked", False)
                ),
            },
            "downstream": {
                key: deepcopy(_session_value(session_state, key))
                for key in (
                    "grid_lock",
                    "abm_design_locked",
                    "lifecycle_locked",
                    "lifecycle_locked_payload",
                    "exposure_locked",
                    "sim_loop_locked",
                )
            },
        }
    )


def _fresh_app() -> AppTest:
    return AppTest.from_file(str(HARNESS), default_timeout=30).run(timeout=30)


def _select_ollama_and_lock_provider(app: AppTest) -> AppTest:
    set_group_provider(app, 'generator', 'Ollama')
    set_group_provider(app, 'agent', 'Ollama')
    app.radio(key='preview_llm_group').set_value('Generator').run()
    return app


@pytest.fixture(autouse=True)
def isolated_provider_store(tmp_path, monkeypatch):
    (tmp_path / 'openrouter.json').write_text('{"apikey":"fixture-key"}')
    monkeypatch.setattr(panel, 'CONFIG_DIR', tmp_path)
    def offline(*args, **kwargs):
        raise AssertionError('Unexpected live provider request')
    monkeypatch.setattr('requests.sessions.Session.request', offline)


def _descriptor(*, model: str = "hermes-4:405b") -> dict[str, Any]:
    return {
        "provider": "ollama",
        "model": model,
        "timeout": 120,
        "request_kwargs": {
            "max_tokens": 4096,
            "temperature": 0.7,
            "top_p": 1.0,
            "reasoning_effort": "off",
        },
        "concurrent_requests": 1,
        "api_key_status": "available",
    }


def test_provider_edits_only_change_their_role_until_group_commit() -> None:
    app = _fresh_app()
    initial = canonical_llm_snapshot(app.session_state)
    ns = GENERATOR_ROLE_NAMESPACES['planner']
    app.selectbox(key=_key('provider_selectbox', ns)).set_value('Ollama').run()
    app.selectbox(key=_key('model_selectbox', ns)).set_value('hermes-4:70b').run()
    app.number_input(key=_key('timeout', ns)).set_value(180).run()
    app.slider(key=_key('param_ollama_temperature', ns)).set_value(0.35).run()
    edited = canonical_llm_snapshot(app.session_state)
    assert edited['aggregate'] == initial['aggregate']
    assert edited['roles']['generator.planner']['draft']['provider'] == 'ollama'
    assert edited['roles']['generator.planner']['draft']['request_kwargs']['temperature'] == 0.35
    app.button(key='preview_llm_lock_generator').click().run()
    locked = canonical_llm_snapshot(app.session_state)
    assert not app.exception and not locked['aggregate']['all_locked']
    assert all(locked['roles']['generator.' + role]['llm_locked'] for role in GENERATOR_ROLE_NAMESPACES)
    assert all(not locked['roles']['agent.' + role]['llm_locked'] for role in AGENT_NAMESPACES)
    assert locked['aggregate']['generator']['planner']['model'] == 'hermes-4:70b'
    assert locked['aggregate']['generator']['responder']['provider'] == 'openrouter'


def test_complete_group_lock_and_unlock_outcomes() -> None:
    app = _select_ollama_and_lock_provider(_fresh_app())
    app.button(key='preview_llm_lock_generator').click().run()
    app.radio(key='preview_llm_group').set_value('Agent').run()
    app.button(key='preview_llm_lock_agent').click().run()
    complete = canonical_llm_snapshot(app.session_state)
    assert complete['aggregate']['all_locked'] and complete['global']['provider_locked']
    frozen = deepcopy(complete['aggregate']['generator'])
    app.button(key='preview_llm_unlock_agent').click().run()
    partial = canonical_llm_snapshot(app.session_state)
    assert not partial['aggregate']['all_locked']
    assert partial['aggregate']['generator'] == frozen
    assert all(value is None for value in partial['aggregate']['agent'].values())


def test_abm_locks_do_not_block_group_unlock_but_active_runs_do() -> None:
    app = _select_ollama_and_lock_provider(_fresh_app())
    app.button(key='preview_llm_lock_generator').click().run()
    for key in ('grid_lock', 'abm_design_locked', 'lifecycle_locked', 'exposure_locked', 'sim_loop_locked'):
        app.session_state[key] = True
    app.run()
    assert not app.button(key='preview_llm_unlock_generator').disabled
    before = canonical_llm_snapshot(app.session_state)
    app.session_state['simulation_headless_project_active'] = True
    app.run()
    assert app.button(key='preview_llm_unlock_generator').disabled
    assert canonical_llm_snapshot(app.session_state) == before


def test_collector_and_publisher_are_current_and_detached() -> None:
    state: dict[str, Any] = {}
    shared_keys = panel._state_keys(SHARED_PROVIDER_NAMESPACE)
    state[shared_keys["provider_locked"]] = True
    state[shared_keys["locked_provider"]] = "ollama"
    for namespace in list(GENERATOR_ROLE_NAMESPACES.values()) + list(
        AGENT_NAMESPACES.values()
    ):
        keys = panel._state_keys(namespace)
        state[keys["llm_locked"]] = True
        state[keys["locked"]] = _descriptor()

    collected = collect_sim_engine_llm_configuration(state)
    assert collected["all_locked"] is True
    assert set(collected["generator"]) == set(
        SIM_ENGINE_GENERATOR_LLM_ROLES
    )
    assert set(collected["agent"]) == set(SIM_ENGINE_AGENT_LLM_ROLES)

    published = publish_sim_engine_llm_configuration(state)
    assert state["sim_engine_llm_configuration"] == collected
    assert state["provider_locked"] is True
    assert state["llm_locked"] is True
    published["generator"]["planner"]["timeout"] = 600
    assert state["sim_engine_llm_configuration"]["generator"]["planner"][
        "timeout"
    ] == 120

    planner_keys = panel._state_keys(GENERATOR_ROLE_NAMESPACES["planner"])
    state[planner_keys["llm_locked"]] = False
    republished = publish_sim_engine_llm_configuration(state)
    assert republished["all_locked"] is False
    assert republished["generator"]["planner"] is None
    assert state["llm_locked"] is False


def test_provider_credentials_host_and_connection_keep_current_behavior() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        with patch.object(panel, 'CONFIG_DIR', Path(temp_dir)):
            app = _fresh_app()
            ns = GENERATOR_ROLE_NAMESPACES['planner']
            assert app.button(key='preview_llm_lock_generator').disabled
            app.text_input(key=_key('api_key_openrouter', ns)).set_value('test-key').run()
            assert panel._read_provider_config('openrouter') == {'apikey': 'test-key'}
            assert not app.button(key='preview_llm_lock_generator').disabled
            app.selectbox(key=_key('provider_selectbox', ns)).set_value('Ollama').run()
            app.text_input(key=_key('ollama_host', ns)).set_value('http://127.0.0.1:11435').run()
            assert panel._read_provider_config('ollama') == {'host': 'http://127.0.0.1:11435'}
            with patch.object(panel.requests, 'get', return_value=Mock(status_code=204)) as get:
                app.button(key=_key('test_ollama', ns)).click().run()
            get.assert_called_once_with('http://127.0.0.1:11435', timeout=5)
            assert app.session_state[_key('ollama_connection_ok', ns)]


def test_unlock_group_preserves_role_provider_model_and_inputs() -> None:
    app = _select_ollama_and_lock_provider(_fresh_app())
    before = canonical_llm_snapshot(app.session_state)
    app.button(key='preview_llm_lock_generator').click().run()
    app.button(key='preview_llm_unlock_generator').click().run()
    after = canonical_llm_snapshot(app.session_state)
    assert not after['aggregate']['all_locked'] and not after['global']['provider_locked']
    assert {key: value['draft'] for key, value in after['roles'].items()} == {
        key: value['draft'] for key, value in before['roles'].items()}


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


def test_llm_fragment_structure_and_main_interface_contract() -> None:
    source = PANEL_SOURCE.read_text(encoding="utf-8")
    module = ast.parse(source)
    for function_name in (
        "render_sim_engine_llm_configuration",
        "_render_shared_provider_stage",
        "render_llm_config_panel_sim_engine",
    ):
        assert _has_fragment_decorator(_function_node(module, function_name))
    assert "def collect_sim_engine_llm_configuration(" in source
    assert "def publish_sim_engine_llm_configuration(" in source
    assert "@st.cache_data" not in source
    assert "@st.cache_resource" not in source
    assert "st.form(" not in source

    shared_source = ast.get_source_segment(
        source,
        _function_node(module, "_render_shared_provider_stage"),
    ) or ""
    standalone_provider_source = ast.get_source_segment(
        source,
        _function_node(module, "_render_role_provider_stage"),
    ) or ""
    role_source = ast.get_source_segment(
        source,
        _function_node(module, "render_llm_config_panel_sim_engine"),
    ) or ""
    workspace_source = ast.get_source_segment(
        source,
        _function_node(module, "render_sim_engine_llm_configuration"),
    ) or ""
    assert shared_source.count("st.rerun()") == 2
    assert standalone_provider_source.count("st.rerun()") == 2
    role_tree = _function_node(module, "render_llm_config_panel_sim_engine")
    role_rerun_calls = [
        node
        for node in ast.walk(role_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_rerun_after_role_lock_change"
    ]
    assert len(role_rerun_calls) == 2
    assert all(
        {keyword.arg for keyword in call.keywords}
        == {"before", "after", "shared_mode", "configuration_fragment_key"}
        for call in role_rerun_calls
    )
    assert "st.rerun(" not in role_source
    assert "st.columns(" not in shared_source
    assert 'render_llm_workspace(' in workspace_source
    assert '_render_shared_provider_stage(' not in workspace_source
    assert len(set(GENERATOR_ROLE_NAMESPACES.values())) == 3
    assert len(set(AGENT_NAMESPACES.values())) == 6
    assert not set(GENERATOR_ROLE_NAMESPACES.values()) & set(
        AGENT_NAMESPACES.values()
    )

    interface_source = INTERFACE_SOURCE.read_text(encoding="utf-8")
    assert 'key="llm_configuration_workspace"' in interface_source
    assert 'key="lifecycle_exposure_workspace"' in interface_source
    assert "[1, 1]" in interface_source
    assert "[0.2, 0.2, 0.8]" not in interface_source
    assert 'st.header("LLM Configuration")' in interface_source
    assert "st.session_state.sim_engine_llm_configuration = (\n            render_sim_engine_llm_configuration()" not in interface_source
