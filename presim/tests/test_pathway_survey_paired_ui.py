"""Streamlit checks for the shared-plan review, respondent cards, and paired results."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pre_simulation.pathway_builder.survey import api, ui
from pre_simulation.pathway_builder.survey.live_view import merge_preview
from pre_simulation.pathway_builder.survey.progress import compact_agent_view
from test_pathway_survey_graph_ui import graph_app
from test_pathway_survey_native import Fixture, QUESTIONS, DESC


def assert_usable(app):
    assert not app.exception, [w.message for w in app.exception]
    assert not app.error, [w.value for w in app.error]


@pytest.fixture(autouse=True)
def restore_main(monkeypatch):
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])


def test_composer_submits_paired_design_and_review_count(graph_app, monkeypatch):
    state = graph_app
    calls = []
    state.kwargs.update(models_ready=True, descriptors=dict.fromkeys(("planner", "decomposition", "chat"), DESC))
    monkeypatch.setattr(state.repository, "load_completed_run", lambda *args: SimpleNamespace(manifest_backed=True),
                        raising=False)

    def prepare(*args, **kwargs):
        calls.append(kwargs)
        state.view["state"].update(status="awaiting_review", sim_id="survey1", plan_fingerprint="review")
        state.view["plan"] = {"questions": QUESTIONS[:2]}
        state.view["request"]["respondent_design"] = {"mode": kwargs["respondent_design"], "base_agent_count": 3}
        state.saved = [{"sim_id": "survey1", "respondent_mode": kwargs["respondent_design"]}]
        return "survey1"

    monkeypatch.setattr(ui, "prepare_survey", prepare)
    app = state.app.run()
    assert_usable(app)
    radio = next(widget for widget in app.radio if widget.label == "Respondent type")
    assert radio.options == ["Pathway agents", "Paired: pathways and profile only", "Profile-only agents"]
    assert radio.value == "pathway"
    radio.set_value("paired")
    app.number_input[0].set_value(3)
    app.text_area[0].set_value("Q1: Are you ready?\ntype: single\noptions: Yes/No")
    next(w for w in app.button if w.label == "Prepare survey").click().run()
    assert_usable(app)
    assert [(c["respondent_design"], c["agent_count"]) for c in calls] == [("paired", 3)]
    assert "**Respondents:** 3 agents × 2 respondent types = 6 respondents" in [w.value for w in app.markdown]
    assert next(w for w in app.selectbox if w.label == "sim_id").options == ["survey1 · Paired"]


def test_card_and_preview_labels_preserve_checkpoint_ids():
    aid, label = "17::profile_only", "17 · Profile only"
    snapshot = {"pipeline_stage": "answering", "phase": "memory"}
    card = compact_agent_view(aid, 2, {}, snapshot, label=label)
    assert card.major_label == "Agent 17 · Profile only · Answering questions"
    assert card.major_key == "agent.17::profile_only.answering"
    assert compact_agent_view("17", 2, {}, snapshot).major_label == "Agent 17 · Answering questions"
    read = {"snapshot": {"entries": [{"agent_id": aid, "role": "responder", "question_id": "Q1"},
                                     {"agent_id": aid, "role": "decomposition", "question_ids": ["Q1", "Q2"]}]}}
    entries = merge_preview(None, read, label=label)["entries"]
    assert [item["label"] for item in entries] == [
        "Agent 17 · Profile only · Q1 · Responder · call 1",
        "Agent 17 · Profile only · Batch 1/1 · Q1, Q2 · Decomposition · call 1",
    ]
    assert all(e["agent_id"] == aid for e in entries)
    assert merge_preview(None, read)["entries"][0]["label"].startswith("Agent 17::profile_only · Q1")


def _run_survey_app(fixture, monkeypatch):
    sources = {s["agent_id"]: s for s in fixture.store.input()["agents"]}
    repository = SimpleNamespace(
        list_completed_chat_runs=lambda _: [SimpleNamespace(run_id="source_run")],
        list_completed_chat_profiles=lambda *_: [SimpleNamespace(agent_id=aid, label=aid) for aid in fixture.ids],
        load_completed_chat_profile=lambda _pid, _run, aid: sources.get(aid, sources[next(iter(sources))]),
    )
    arguments = dict(project_store=fixture.projects, project_id=fixture.pid, repository=repository,
                     descriptors={}, embedding_settings={}, models_ready=False, parse_batch_row=None, normalise_rows=None,
                     run_label=lambda run: run.run_id, render_graph=lambda *a, **kw: None,
                     route_dataframe=lambda *a: pd.DataFrame(), pathway_status=lambda *a: (set(), set()),
                     fact_status=lambda *a: (set(), set()))
    monkeypatch.setattr(ui, "_paired_test_arguments", arguments, raising=False)
    return AppTest.from_string("""
import importlib
from shared_ui import survey_progress_grid
# Each AppTest creates its own Streamlit component registry.
importlib.reload(survey_progress_grid)
from pre_simulation.pathway_builder.survey import ui
ui.render_survey(**ui._paired_test_arguments)
""", default_timeout=12).run()


@pytest.mark.parametrize("mode", ["paired", "pathway", "profile_only"])
def test_review_cards_and_closed_question_results(tmp_path, monkeypatch, mode):
    f = Fixture(tmp_path, monkeypatch, count=2, questions=QUESTIONS[:2], respondent_design=mode)
    f.run()
    assert f.store.state()["status"] == "awaiting_review"
    # Use the real approval command even if another AppTest replaced the module attribute.
    monkeypatch.setattr(ui, "approve_survey", api.approve_survey)
    app = _run_survey_app(f, monkeypatch)
    assert_usable(app)
    descriptions = [w.value for w in app.markdown if w.value.startswith("**Respondents:**")]
    assert descriptions == {"paired": ["**Respondents:** 2 agents × 2 respondent types = 4 respondents"],
                            "profile_only": ["**Respondents:** 2 profile-only respondents"], "pathway": []}[mode]
    next(w for w in app.button if w.label == "Run survey").click().run()
    assert_usable(app)
    board = next(node.proto for node in app.get("bidi_component") if "survey_progress_grid" in node.proto.component_name)
    slots = json.loads(board.json)["slots"]
    expected = [a["agent_id"] for a in f.store.input()["agents"]]
    assert [s["key"] for s in slots] == [f"{f.sid}:agent:{aid}" for aid in expected]
    for aid, slot in zip(expected, slots):
        html = slot["progress_html"]
        if aid.endswith("::profile_only"):
            assert f"Agent {aid.split('::')[0]} · Profile only · Answering questions" in html
            assert "Preparing questions" not in html and "Retrieving evidence" not in html
        else:
            label = aid + (" · Pathways" if mode == "paired" else "")
            assert f"Agent {label} · Preparing questions" in html
        assert "Waiting to start" in html

    f.run()
    assert f.store.state()["status"] == "completed"
    app = _run_survey_app(f, monkeypatch)
    assert_usable(app)
    table = next(w.value for w in app.dataframe if "answer_status" in w.value.columns)
    if mode == "paired":
        assert "Same answer in 2 of 2 pairs" in [w.value for w in app.caption]
        assert table["respondent_type"].tolist() == ["Pathways", "Profile only"] * 2
        assert table["agent_id"].tolist() == ["owner0", "owner0", "owner1", "owner1"]
        chart = json.loads(app.get("vega_lite_chart")[0].proto.spec)["encoding"]
        assert chart["x"]["field"] == "Percent" and chart["color"]["field"] == "Respondent type"
        assert chart["yOffset"]["field"] == "Respondent type"
        for choice in ("Pathways", "Profile only"):
            app.segmented_control[0].set_value(choice).run()
            assert_usable(app)
            filtered = next(w.value for w in app.dataframe if "answer_status" in w.value.columns)
            assert filtered["agent_id"].tolist() == f.ids
            assert ("Profile-only respondents receive no pathways." in [w.value for w in app.caption]) == (choice == "Profile only")
    else:
        assert not app.segmented_control
        assert len(table) == 2
        assert ("respondent_type" in table.columns) == (mode == "profile_only")
        assert ("Profile-only respondents receive no pathways." in [w.value for w in app.caption]) == (mode == "profile_only")

    if mode == "paired":
        next(w for w in app.selectbox if w.label == "Graph view").set_value("Survey evidence").run()
        assert_usable(app)
        assert next(w for w in app.selectbox if w.label == "Agent profile").options == [
            "owner0 · Pathways", "owner0 · Profile only", "owner1 · Pathways", "owner1 · Profile only"]
        # Existing acceptance app runs the production PyVis graph and route builder.
        (tmp_path / "manifest.json").write_text(json.dumps({
            "project_root": str(f.projects.root_dir), "project_id": f.pid, "sim_id": f.sid}))
        monkeypatch.setenv("SURVEY_NATIVE_FIXTURE", str(tmp_path))
        script = Path(__file__).parent / "fixtures/survey_native_view.py"
        graph = AppTest.from_file(str(script), default_timeout=15).run()
        next(w for w in graph.selectbox if w.label == "Agent profile").set_value("owner0::profile_only").run()
        assert_usable(graph)
        route = next(w.value for w in graph.dataframe if "From" in w.value.columns)
        assert route["From"].str.contains("V1 — constraint").any()
        assert graph.get("iframe")
