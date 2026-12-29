"""Save and restore the real model-independent Execution authoring state."""
from copy import deepcopy

import pytest

from simulation_artifacts import ArtifactValidationError
from tests.test_dashboard_workflow_integration import advance_to_policies, configure_models, workflow_app
from tests.test_dashboard_project_integration import repository
from tests.test_dashboard_topology_integration import button


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMULATION_CONTINUATION_STORE_ROOT", str(tmp_path / "continuation"))
    monkeypatch.setattr(
        "simulation_engine.headless.start_simulation_run",
        lambda *args, **kwargs: pytest.fail("A draft must never launch a simulation"),
    )


@pytest.mark.parametrize("layout", ["Preview", "Original"])
def test_execution_before_models_save_reload_and_complete(workflow_app, layout):
    app = workflow_app
    advance_to_policies(app, configure_llm=False)
    button(app, "Lock Lifecycle Configuration").click().run()
    button(app, "Lock Exposure Design").click().run()
    button(app, "Execution").click().run()
    app.button(key="sim_loop_add_tag_btn").click().run()
    app.selectbox(key="sim_loop_agent_type").set_value("fixture").run()
    app.button(key="sim_loop_commit_agent_condition_btn").click().run()
    app.button(key="sim_loop_commit_agent_condition_btn").click().run()
    app.button(key="sim_loop_add_flow_btn").click().run()
    app.button(key="lock_sim_loop_btn").click().run()
    assert not app.exception
    assert app.session_state["sim_loop_locked"]
    assert not app.session_state["llm_locked"] and not app.session_state["provider_locked"]
    assert button(app, "Run").disabled
    keys = (
        "locked_abm_payload", "lifecycle_locked_payload", "exposure_locked_payload",
        "locked_execution_plan", "locked_conditional_execution", "locked_decision_point_hooks",
        "sim_engine_llm_configuration",
    )
    frozen = {key: deepcopy(app.session_state[key]) for key in keys}
    button(app, "Layer view").click().run()
    app.session_state["_simulation_dashboard_layout_override"] = layout
    app.run()
    if layout == "Preview":
        button(app, "Project & artefacts").click().run()
    pid = app.session_state["active_simulation_project_id"]
    app.text_input(key=f"simulation_artifact_name_{pid}").set_value("Bushfire Warning checkpoint").run()
    app.button(key="save_artifact_btn").click().run()
    assert not app.exception
    assert not app.error
    records = repository().discover(pid).records
    assert len(records) == 1 and records[0].status == "draft"
    saved = records[0]
    assert repository().load(saved.artifact_id).snapshot.simulation_loop["sim_loop_locked"]

    # A real upstream UI action changes the session before the saved draft is loaded.
    app.session_state["_simulation_dashboard_layout_override"] = "Preview"
    app.run()
    button(app, "ABM view").click().run()
    button(app, "Execution").click().run()
    app.button(key="unlock_sim_loop_btn").click().run()
    assert not app.session_state["sim_loop_locked"]
    button(app, "Layer view").click().run()
    app.session_state["_simulation_dashboard_layout_override"] = layout
    app.run()
    if layout == "Preview":
        button(app, "Project & artefacts").click().run()
    app.selectbox(key="artifact_catalog_selector").set_value(saved.artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception
    assert not app.error
    assert app.session_state["last_loaded_artifact_id"] == saved.artifact_id
    assert app.session_state["sim_loop_locked"]
    assert {key: app.session_state[key] for key in keys} == frozen
    assert not app.session_state["llm_locked"] and not app.session_state["provider_locked"]

    app.session_state["_simulation_dashboard_layout_override"] = "Preview"
    app.run()
    assert button(app, "Run").disabled
    button(app, "ABM view").click().run()
    button(app, "Parameters").click().run()
    assert not app.exception and not app.error
    configure_models(app)
    assert app.session_state["sim_loop_locked"]
    assert app.session_state["locked_execution_plan"] == frozen["locked_execution_plan"]
    assert not button(app, "Run").disabled
    button(app, "Run").click().run()
    assert not app.button(key="run_simulation_btn").disabled


def test_save_feedback_distinguishes_name_and_design_errors(workflow_app, monkeypatch):
    app = workflow_app
    button(app, "Layer view").click().run()
    button(app, "Project & artefacts").click().run()
    pid = app.session_state["active_simulation_project_id"]
    app.text_input(key=f"simulation_artifact_name_{pid}").set_value("   ").run()
    app.button(key="save_artifact_btn").click().run()
    assert not app.exception
    feedback = "\n".join(str(x.value) for x in app.error)
    assert "Enter an artifact name between 1 and 100 characters." in feedback
    assert repository().discover(pid).records == ()

    def reject_design(*args, **kwargs):
        raise ArtifactValidationError("Private diagnostic /Users/example/artifact.json")

    monkeypatch.setattr("simulation_artifacts.ArtifactRepository.save", reject_design)
    app.text_input(key=f"simulation_artifact_name_{pid}").set_value("Valid checkpoint").run()
    app.button(key="save_artifact_btn").click().run()
    assert not app.exception
    feedback = "\n".join(str(x.value) for x in app.error)
    assert "Review the current simulation design and try again." in feedback
    assert "artifact name" not in feedback.lower()
    assert "Private diagnostic" not in feedback
    assert repository().discover(pid).records == ()


@pytest.mark.parametrize("missing_roles", [("planner", "responder", "tool"), ("tool",)])
def test_partial_model_draft_restores_individual_role_locks(workflow_app, missing_roles):
    from simulation_engine.llm import llm_config_panel_sim_engine as panel
    from tests.test_artifact_catalog_app import ArtifactCatalogAppTests

    app = workflow_app
    advance_to_policies(app, configure_llm=False)
    button(app, "Layer view").click().run()
    ArtifactCatalogAppTests._install_locked_llm_state(app)
    for role in missing_roles:
        namespace = panel.GENERATOR_ROLE_NAMESPACES[role]
        app.session_state[f"llm_locked_{namespace}"] = False
        app.session_state[f"llm_config_locked_{namespace}"] = None
    state = dict(app.session_state.filtered_state)
    bundle = panel.publish_sim_engine_llm_configuration(state)
    app.session_state["sim_engine_llm_configuration"] = deepcopy(bundle)
    app.session_state["llm_locked"] = False
    button(app, "Project & artefacts").click().run()
    assert not bundle["all_locked"]
    pid = app.session_state["active_simulation_project_id"]
    app.button(key="save_artifact_btn").click().run()
    assert not app.exception and not app.error
    record, = repository().discover(pid).records
    assert record.status == "draft"
    assert repository().load(record.artifact_id).snapshot.llm_configuration == bundle
    app.selectbox(key="artifact_catalog_selector").set_value(record.artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception and not app.error
    assert app.session_state["last_loaded_artifact_id"] == record.artifact_id
    assert app.session_state["sim_engine_llm_configuration"] == bundle
    restored = app.session_state.filtered_state
    for role, namespace in panel.GENERATOR_ROLE_NAMESPACES.items():
        # Reset roles intentionally have no namespaced key until their panel mounts.
        assert bool(restored.get(f"llm_locked_{namespace}", False)) == (role not in missing_roles)
    assert all(restored[f"llm_locked_{namespace}"] for namespace in panel.AGENT_NAMESPACES.values())
    assert not app.session_state["llm_locked"]
    assert button(app, "Run").disabled
