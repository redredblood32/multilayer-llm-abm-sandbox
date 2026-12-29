"""Production-path harness for structured designs.

Runs the real ``interface_v0.0004_1.py`` in AppTest against temporary
project and artifact roots. A published fixture network is imported through
the real import function, the native locks are applied through their real
callbacks, and every structure step calls the same functions the workspace
controls call. No provider is contacted: the LLM bundle is the locked
offline Ollama descriptor and simulations are never started.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Iterator
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from tests.fragment_app_test import FragmentAppTest
from tests.fixtures import structure_production_driver as driver
from test_pre_simulation_project_reader import _make_project

APP = Path(__file__).parent / "fixtures" / "structure_production_app.py"

PROMPT_DESIGN = {
    "schema_version": "simulation_agent_prompt_design.v3",
    "task_planner_instructions": "Plan the authored task.",
    "responder_instructions": "Answer using the evidence.",
    "authored_task": "Assess the current state.",
    "authored_items": [{
        "item_id": "A1", "kind": "question", "text": "What is the current state?",
        "authored_subitem_ordinal": 1,
        "outcome_contract": {"mode": "open_response",
                             "options": [{"key": "OPEN_RESPONSE", "label": "Open response"}]},
    }],
}


def agent(element_id: str, agent_type: str) -> dict[str, Any]:
    return {
        "element_id": element_id, "element_type": "agent", "agent_type": agent_type,
        "label": element_id, "profile": {"age": 30}, "pathways": [],
        "agent_prompt_design": deepcopy(PROMPT_DESIGN),
    }


def generator(element_id: str) -> dict[str, Any]:
    return {"element_id": element_id, "element_type": "generator", "label": element_id}


def layer(key: str, nodes: list[dict[str, Any]], edges: list[tuple[str, str]] = ()) -> dict[str, Any]:
    return {
        "meta": {"kind": "isolated_layer_network", "layer_key": key},
        "network": {
            "clusters": [], "standalone_nodes": nodes,
            "edges": [{"source_element_id": s, "target_element_id": t} for s, t in edges],
        },
    }


class Harness:
    def __init__(self, root: Path):
        self.root = root
        self.app: FragmentAppTest | None = None

    @property
    def state(self):
        return self.app.session_state

    @property
    def view(self) -> dict[str, Any]:
        """A plain-dict copy of session state for read-only helpers."""
        return deepcopy(dict(self.app.session_state.filtered_state))

    def start(self) -> "Harness":
        driver.reset()
        self.app = FragmentAppTest.from_file(str(APP), default_timeout=60).run()
        self._check()
        return self

    def call(self, label: str, fn: Callable[[dict[str, Any]], Any]) -> Any:
        """Run ``fn(interface_globals)`` where Streamlit runs callbacks, then render."""
        driver.queue(label, fn)
        self.app.run()
        self._check()
        if label in driver.ERRORS:
            raise driver.ERRORS.pop(label)
        return driver.RESULTS.pop(label, None)

    def _check(self) -> None:
        assert not self.app.exception, [item.value for item in self.app.exception]

    # --- native setup through the real controls ------------------------------------

    def import_network(self) -> None:
        def importer(g):
            from simulation_engine.shared import pre_simulation_project_reader as reader
            listing = reader.list_network_publication_metadata(force_refresh=True)
            publication = listing.publications[0]
            token = {"revision": publication.revision, "fingerprint": publication.publication_fingerprint,
                     "root": str(listing.project_root)}
            g["_apply_project_network_import"](publication.project_id, token)
        self.call("import", importer)

    def _button(self, *, key: str | None = None, label: str | None = None, prefix: str | None = None):
        for item in self.app.button:
            if (key and item.key == key) or (label and item.label == label) or (
                    prefix and str(item.key).startswith(prefix)):
                return item
        raise KeyError(key or label or prefix)

    def click(self, **selector) -> None:
        self._button(**selector).click().run()
        self._check()

    def lock_native(self) -> None:
        """Network, LLM bundle, grid, spawn, ABM, lifecycle and exposure locks.

        The native lock buttons render in the Original layout; the workspace
        returns to Preview afterwards, as an ordinary session uses.
        """
        self.state["_simulation_dashboard_layout_override"] = "Original"
        self.app.run()
        self.click(label="Lock")
        install_offline_llm(self.app)
        self.app.run()
        self.click(label="Lock grid size")
        for index in range(len(self.app.selectbox(key="abm_spawn_selected_layer_id").options)):
            self.app.selectbox(key="abm_spawn_selected_layer_id").select_index(index).run()
            self.click(prefix="abm_spawn_save_layer_")
        self.click(key="abm_spawn_lock_btn")
        self.click(prefix="save_button_")
        self.click(key="lock_abm_design_btn")
        self.click(key="lock_lifecycle_configuration_btn")
        self.click(key="lock_exposure_design_btn")
        for key in ("is_network_locked", "abm_spawn_design_locked", "abm_design_locked",
                    "lifecycle_locked", "exposure_locked", "llm_locked"):
            assert self.state[key] is True, key
        del self.state["_simulation_dashboard_layout_override"]
        self.app.run()
        self._check()

    # --- production calls ------------------------------------------------------------------

    def workspace_action(self, name: str, *args: Any) -> Any:
        """Queue a control callback as its button does, then apply it as the workspace does."""
        def apply(g):
            import streamlit as st
            from simulation_engine.interface_designs import execution_structure_controls as ctl
            from simulation_engine.interface_designs import execution_workspace_view as ewv
            content = g["_build_preview_execution_content"]()
            fn = getattr(ctl, name)
            with g["runtime_authoring_context"](lambda: g["_require_active_idle_simulation_project"](
                    st.session_state.get(g["ACTIVE_SIMULATION_PROJECT_KEY"]))):
                ctl.queue_factory(fn)(*args)
                ewv._consume_action(content)
            return st.session_state.get("sim_structure_error")
        return self.call(name, apply)

    def edit(self, label: str, fn: Callable[[Any, Any], Any]) -> Any:
        """``fn(session_state, content)`` with the workspace's real content."""
        def apply(g):
            import streamlit as st
            return fn(st.session_state, g["_build_preview_execution_content"]())
        return self.call(label, apply)

    def commit_agent_stage(self, *, agent_type: str | None = None, agent_ids=(), layer=None,
                           target: str | None = None) -> Any:
        """Fill the native condition form and press its commit, through the editor factory."""
        def apply(g):
            import streamlit as st
            from simulation_engine.interface_designs import execution_structure_controls as ctl
            from simulation_engine.interface_designs import execution_structures as xs
            from simulation_engine.interface_designs import sim_loop_config as loop
            state = st.session_state
            state["sim_loop_agent_layer"] = layer
            state["sim_loop_agent_type"] = agent_type
            state["sim_loop_agent_ids"] = list(agent_ids)
            if target is not None:
                state[xs.STAGE_TARGET_KEY] = target
            ctl._editor_factory(g["_build_preview_execution_content"]())(loop._on_sim_loop_commit_agent_condition)()
            return state.get(ctl.STAGE_ERROR_KEY)
        return self.call("commit_agent_stage", apply)

    def commit_generator_stage(self, generator_id: str, *, target: str | None = None) -> Any:
        def apply(g):
            import streamlit as st
            from simulation_engine.interface_designs import execution_structure_controls as ctl
            from simulation_engine.interface_designs import execution_structures as xs
            from simulation_engine.interface_designs import sim_loop_config as loop
            state = st.session_state
            state["sim_loop_generator_picker"] = generator_id
            if target is not None:
                state[xs.STAGE_TARGET_KEY] = target
            ctl._editor_factory(g["_build_preview_execution_content"]())(loop._on_sim_loop_commit_generator_stage)()
            return state.get(ctl.STAGE_ERROR_KEY)
        return self.call("commit_generator_stage", apply)

    def add_flow(self) -> Any:
        error = self.workspace_action("act_add_flow")
        return error or self.state["conditional_execution_add_error"]

    def lock(self) -> Any:
        return self.workspace_action("act_lock", None)

    def unlock(self) -> Any:
        return self.workspace_action("act_unlock", None)

    def step_0(self) -> dict[str, Any]:
        return self.call("step_0", lambda g: deepcopy(g["build_step_0_plan"]()))

    def save(self, name: str) -> str:
        def apply(g):
            import streamlit as st
            record = g["_save_current_simulation_design_artifact"](
                project_id=st.session_state[g["ACTIVE_SIMULATION_PROJECT_KEY"]], name=name)
            return record.artifact_id
        return self.call("save_" + name, apply)

    def reopen(self, artifact_id: str) -> None:
        """Deferred artifact load, applied by the real bootstrap on the next run."""
        def queue(g):
            import streamlit as st
            project = st.session_state[g["ACTIVE_SIMULATION_PROJECT_KEY"]]
            st.session_state[g["PENDING_ARTIFACT_LOAD_KEY"]] = {
                "project_id": project, "artifact": g["ARTIFACT_REPOSITORY"].load(artifact_id)}
        self.call("reopen", queue)
        failure = self.state["artifact_restore_failure"] if "artifact_restore_failure" in self.state else None
        assert not failure, failure


def install_offline_llm(app) -> dict[str, Any]:
    """The locked LLM bundle a completed configuration stores; no file or provider access."""
    descriptor = {
        "provider": "ollama", "model": "hermes-4:405b", "timeout": 120,
        "request_kwargs": {"temperature": 0.2, "max_tokens": 512, "top_p": 0.9, "seed": 42,
                           "reasoning_effort": "off"},
        "concurrent_requests": 1, "api_key_status": "available",
    }
    namespaces = ["sim_engine_generator_" + role for role in ("planner", "responder", "tool")]
    namespaces += ["sim_engine_agent_" + role for role in (
        "task_planner", "decomposition", "responder", "summary", "tool_planner", "tool_execution")]
    for namespace in namespaces:
        app.session_state[f"provider_locked_{namespace}"] = True
        app.session_state[f"locked_provider_{namespace}"] = "ollama"
        app.session_state[f"llm_locked_{namespace}"] = True
        app.session_state[f"llm_payload_descriptor_{namespace}"] = deepcopy(descriptor)
        app.session_state[f"llm_config_locked_{namespace}"] = deepcopy(descriptor)
    bundle = {
        "schema_version": "simulation_engine_llm_configuration.v2",
        "generator": {role: deepcopy(descriptor) for role in ("planner", "responder", "tool")},
        "agent": {role: deepcopy(descriptor) for role in (
            "task_planner", "decomposition", "responder", "summary", "tool_planner", "tool_execution")},
        "all_locked": True,
    }
    app.session_state["sim_engine_llm_configuration"] = bundle
    app.session_state["llm_locked"] = True
    app.session_state["provider_locked"] = True
    return bundle


def backend_load(plan: dict[str, Any], root: Path):
    """Load a complete Step 0 through the normal processor entry point, offline."""
    from structures_phase1_fixture import ScriptedProvider, make_engine
    provider = ScriptedProvider()
    engine = make_engine(plan, root, provider)
    return engine, provider


@contextmanager
def environment(layers: list[dict[str, Any]]) -> Iterator[Path]:
    root = Path(tempfile.mkdtemp(prefix="structure_production_"))
    env = {
        "PRE_SIMULATION_PROJECT_ROOT": str(root / "projects"),
        "SIMULATION_ARTIFACT_RUNTIME_ROOT": str(root / "artifacts"),
        "MPLCONFIGDIR": str(root / "matplotlib"),
    }
    import streamlit as st
    import simulation_engine.headless as headless

    def no_run(*args, **kwargs):
        raise AssertionError("No simulation may start in the structure harness")

    with patch.dict(os.environ, env), patch.object(st, "toast", lambda *a, **k: None), \
            patch.object(headless, "start_simulation_run", no_run), \
            patch("simulation_engine.interface_designs.response_preview_panel.render_response_log"):
        _make_project(root / "projects", 1, isolated_layers=layers,
                      publication_agent_count=sum(len(item["network"]["standalone_nodes"]) for item in layers))
        yield root
