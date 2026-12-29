"""Completed-run graph browsing stays independent of survey execution."""
import copy
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from pre_simulation.pathway_builder.survey import ui
from pre_simulation.pathway_builder.checkpoints.runtime import (
    CompletedChatProfileSummary, MemoryPathwayRunRepository, build_chat_profile_artifact_writes,
)
from pre_simulation.pathway_builder.checkpoints.models import (
    AtomicJsonFile, MemoryPathwayProjectStore, ProjectStatus,
)


def source(agent_id):
    return {"agent_id": agent_id, "fingerprint": f"source-{agent_id}",
            "variable_names": ["zeta", "alpha"],
            "profile": {"alpha": "low", "id": agent_id, "zeta": agent_id, "_meta": "hidden"},
            "pathways": [{"kind": "edge", "source_var": "zeta", "target_var": "alpha",
                          "mechanism": f"Pathway for {agent_id}"}]}


class Repository:
    def __init__(self):
        self.sources = {"A": source("A"), "B": source("B")}
        self.loads = []
        self.error = None

    def list_completed_chat_runs(self, project_id):
        return [SimpleNamespace(run_id=value) for value in ("run1", "run2")]

    def list_completed_chat_profiles(self, project_id, run_id):
        return [CompletedChatProfileSummary(aid, "Citizen") for aid in self.sources]

    def load_completed_chat_profile(self, project_id, run_id, agent_id):
        self.loads.append((project_id, run_id, agent_id))
        if self.error:
            raise self.error
        return copy.deepcopy(self.sources[agent_id])


@pytest.fixture
def graph_app(monkeypatch):
    # AppTest temporarily replaces __main__; restore it for multiprocessing tests.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    state = SimpleNamespace(repository=Repository(), saved=[], active=None, graphs=[], answers=[], results=[])
    state.view = {"state": {"status": "completed", "attempt_id": "attempt1", "completed_run_id": "run1"},
                  "plan": {"questions": [{"question_id": "Q1"}]}, "counts": {"completed": 1}, "total": 1,
                  "request": {"agents": [source("A")]}}
    monkeypatch.setattr(ui, "render_deletion_feedback", lambda *a: None)
    monkeypatch.setattr(ui, "render_report_download", lambda *a: None)
    monkeypatch.setattr(ui, "render_delete_survey", lambda *a: None)
    monkeypatch.setattr(ui, "active_survey", lambda *a: state.active)
    monkeypatch.setattr(ui, "reconcile_survey", lambda *a: state.view["state"])
    monkeypatch.setattr(ui, "list_surveys", lambda *a: state.saved)
    monkeypatch.setattr(ui, "_selection_reader", lambda *a: None)
    monkeypatch.setattr(ui, "read_survey_progress", lambda *a, **kw: state.view)
    monkeypatch.setattr(ui, "render_live", lambda *a, **kw: st.caption("Survey progress"))
    monkeypatch.setattr(ui, "template_bytes", lambda: b"template")
    monkeypatch.setattr(ui, "read_survey_question_results", lambda *a, **kw: {"question_id": "Q1"})
    monkeypatch.setattr(ui, "render_results", lambda *a, **kw: state.results.append(kw["result"]))
    monkeypatch.setattr(ui, "graph_interactions", lambda *a: [{"interaction_id": "q1"}])

    def read_answer(*args, **kwargs):
        state.answers.append(args)
        return {"record": {"schema_version": "legacy"}, "fingerprint": "answer1"}

    def render_graph(profile, pathways, **kwargs):
        state.graphs.append((profile, pathways, kwargs))
        cache = kwargs["graph_cache"]
        cache.update(html="cached graph", signature=kwargs["graph_signature"])
        st.caption("Rendered pathway graph")

    monkeypatch.setattr(ui, "read_survey_answer", read_answer)
    kwargs = dict(project_store=object(), project_id="project1", repository=state.repository,
                  descriptors={}, embedding_settings={}, models_ready=False,
                  parse_batch_row=None, normalise_rows=None, run_label=lambda run: run.run_id,
                  render_graph=render_graph, route_dataframe=lambda *a: pd.DataFrame(),
                  pathway_status=lambda *a: ({1}, {1}), fact_status=lambda *a: ({"V1"}, {"V1"}))
    monkeypatch.setattr(ui, "_graph_test_kwargs", kwargs, raising=False)
    state.kwargs = kwargs
    state.app = AppTest.from_string('''
from pre_simulation.pathway_builder.survey import ui
ui.render_survey(**ui._graph_test_kwargs)
''')
    return state


def select(app, label, value):
    return next(widget for widget in app.selectbox if widget.label == label).set_value(value).run()


def assert_usable(app):
    assert not app.exception
    assert not app.error


def test_completed_run_without_survey_renders_and_switches_profiles(graph_app):
    state = graph_app
    app = state.app.run()
    assert_usable(app)
    profile, pathways, kwargs = state.graphs[-1]
    assert list(profile) == ["zeta", "alpha"]
    assert pathways == state.repository.sources["A"]["pathways"]
    assert "interaction_nodes" not in kwargs
    assert not state.answers
    assert next(w for w in app.button if w.label == "Prepare survey").disabled
    signature = kwargs["graph_signature"]
    select(app, "Agent profile", "B")
    assert_usable(app)
    assert state.repository.loads[-1] == ("project1", "run1", "B")
    assert state.graphs[-1][0]["zeta"] == "B"
    assert state.graphs[-1][2]["graph_signature"] != signature
    state.repository.sources["B"]["pathways"] = []
    app.run()
    assert_usable(app)
    assert state.graphs[-1][1] == []


def test_saved_survey_defaults_to_full_graph_and_preserves_results(graph_app):
    state = graph_app
    state.saved = [{"sim_id": "survey1"}]
    app = state.app.run()
    assert_usable(app)
    assert not state.answers
    assert state.results == [{"question_id": "Q1"}]
    select(app, "Graph view", "Survey evidence")
    assert_usable(app)
    assert state.answers
    evidence = state.graphs[-1][2]
    assert evidence["interaction_nodes"] == [{"interaction_id": "q1"}]
    assert evidence["used_pathway_ids"] == {1}
    assert evidence["used_profile_fact_ids"] == {"V1"}
    select(app, "Graph view", "Full pathways")
    assert_usable(app)
    assert "interaction_nodes" not in state.graphs[-1][2]
    assert state.graphs[-1][2]["graph_cache"] is not evidence["graph_cache"]
    assert state.graphs[-1][2]["graph_signature"] != evidence["graph_signature"]


def test_switching_runs_resets_view_and_invalid_profile_selection(graph_app):
    state = graph_app
    state.saved = [{"sim_id": "survey1"}]
    app = state.app.run()
    select(app, "Agent profile", "B")
    select(app, "Graph view", "Survey evidence")
    select(app, "Completed run", "run2")
    assert_usable(app)
    assert state.repository.loads[-1] == ("project1", "run2", "A")
    select(app, "Completed run", "run1")
    assert_usable(app)
    assert next(w for w in app.selectbox if w.label == "Graph view").value == "Full pathways"
    del state.repository.sources["B"]
    app.run()
    assert_usable(app)
    assert state.repository.loads[-1][-1] == "A"


def test_profile_failure_is_local_and_profile_order_invalidates_cache(graph_app):
    state = graph_app
    app = state.app.run()
    signature = state.graphs[-1][2]["graph_signature"]
    state.repository.sources["A"]["variable_names"].reverse()
    app.run()
    assert_usable(app)
    assert list(state.graphs[-1][0]) == ["alpha", "zeta"]
    assert state.graphs[-1][2]["graph_signature"] != signature
    state.repository.error = FileNotFoundError("Missing profile")
    app.run()
    assert not app.exception
    assert "Could not load this agent's pathways" in app.error[0].value
    assert app.text_area[0].label == "Survey questions or instructions"


def test_active_survey_keeps_full_view_and_locks_run(graph_app):
    state = graph_app
    state.saved = [{"sim_id": "survey1"}]
    state.active = "survey1"
    state.view["state"]["status"] = "running"
    app = state.app.run()
    assert_usable(app)
    assert next(w for w in app.selectbox if w.label == "Completed run").disabled
    assert next(w for w in app.selectbox if w.label == "Graph view").value == "Full pathways"
    assert not state.answers
    select(app, "Graph view", "Survey evidence")
    assert_usable(app)
    assert state.answers


def test_deleted_survey_returns_to_full_graph(graph_app):
    state = graph_app
    state.saved = [{"sim_id": "survey1"}]
    app = state.app.run()
    select(app, "Graph view", "Survey evidence")
    state.saved = []
    app.run()
    assert_usable(app)
    assert next(w for w in app.selectbox if w.label == "Graph view").value == "Full pathways"
    assert "interaction_nodes" not in state.graphs[-1][2]


def test_empty_profile_list_keeps_survey_composer_usable(graph_app):
    state = graph_app
    state.repository.sources = {}
    app = state.app.run()
    assert_usable(app)
    assert not state.graphs
    assert any("no agent profiles" in caption.value for caption in app.caption)
    assert next(w for w in app.button if w.label == "Prepare survey").disabled


@pytest.mark.parametrize("manifest_backed", [True, False])
def test_full_graph_uses_real_current_and_legacy_run_repository(graph_app, tmp_path, manifest_backed):
    state = graph_app
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project("Graph browsing")
    repository = MemoryPathwayRunRepository(store)
    started = repository.start_run(project.project_id, frozen_input={}, controller={}, cursor={})
    run_id = started.checkpoint.run_id
    paths = store.run_paths(project.project_id, run_id)
    profile = {"zeta": "A", "alpha": "low"} if manifest_backed else source("A")["profile"]
    rows = [{"id": "A", "agent_type": "Citizen", "vars_and_values": json.dumps(profile),
             "pathways": json.dumps(source("A")["pathways"])}]
    AtomicJsonFile(paths.bundle_json).write({"schema_version": "memory_pathway_bundle.v1", "chat_rows": rows})
    reference = repository.register_plain_file(project.project_id, run_id,
        relative_path=paths.relative(paths.bundle_json), artifact_type="json")
    repository.commit(project.project_id, phase="complete", cursor={}, controller={},
        artifact_writes=build_chat_profile_artifact_writes(rows) if manifest_backed else (),
        artifact_references={"output.bundle_json": reference}, status=ProjectStatus.COMPLETED.value)
    state.kwargs.update(repository=repository, project_id=project.project_id)
    app = state.app.run()
    assert_usable(app)
    assert state.graphs[-1][0] == {"alpha": "low", "zeta": "A"}
    assert state.graphs[-1][1] == source("A")["pathways"]
    assert repository.load_completed_run(project.project_id, run_id).manifest_backed == manifest_backed
