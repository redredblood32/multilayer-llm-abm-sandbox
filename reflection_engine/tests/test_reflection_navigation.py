from __future__ import annotations

import ast
import time
from pathlib import Path

import reflection_engine.Reflection_engine_UI.navigation as navigation
from reflection_engine.Reflection_engine_UI.navigation import (
    NAVIGATION_SECTION,
    NAV_ITEMS,
    UI_ROOT,
)


EXPECTED_LABELS = [
    "Start Reflection",
    "Reflection Dashboard",
    "Export",
]


def _page_link_targets(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "page_link" or not node.args:
            continue
        target = node.args[0]
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            targets.add(target.value)
    return targets


def test_navigation_registry_has_one_ordered_section_and_one_default() -> None:
    assert NAVIGATION_SECTION == "Reflection Engine"
    assert [label for _source, label, _default in NAV_ITEMS] == EXPECTED_LABELS
    assert [source for source, _label, _default in NAV_ITEMS] == [
        "reflection_landing.py",
        "pages/reflection_dashboard.py",
        "pages/3_report.py",
    ]
    assert [source for source, _label, default in NAV_ITEMS if default] == [
        "reflection_landing.py"
    ]
    assert all((UI_ROOT / source).is_file() for source, _label, _default in NAV_ITEMS)


def test_navigation_builder_creates_one_native_section(monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    def fake_page(page: Path, *, title: str, default: bool) -> dict[str, object]:
        value = {"page": page, "title": title, "default": default}
        captured.append(value)
        return value

    monkeypatch.setattr(navigation.st, "Page", fake_page)
    sections = navigation.build_navigation_pages()

    assert list(sections) == ["Reflection Engine"]
    assert sections["Reflection Engine"] == captured
    assert [item["title"] for item in captured] == EXPECTED_LABELS
    assert [item["default"] for item in captured] == [
        True,
        False,
        False,
    ]


def test_router_owns_sidebar_and_pages_do_not_render_a_second_one() -> None:
    app_source = (UI_ROOT / "app.py").read_text(encoding="utf-8")
    assert "st.navigation(" in app_source
    assert 'position="sidebar"' in app_source
    assert "build_navigation_pages()" in app_source

    for source, _label, _default in NAV_ITEMS:
        page_source = (UI_ROOT / source).read_text(encoding="utf-8")
        assert "render_sidebar" not in page_source


def test_page_links_target_registered_page_sources() -> None:
    registered_sources = {source for source, _label, _default in NAV_ITEMS}
    targets: set[str] = set()
    for source, _label, _default in NAV_ITEMS:
        targets.update(_page_link_targets(UI_ROOT / source))

    assert targets
    assert targets <= registered_sources


def wait_for_dashboard(root, kind, key):
    """Wait for the detached builder without relying on AppTest fragment timers."""
    from reflection_engine.emergence_mock.dashboard.prepared import backfill, jobs
    directory, state = backfill.refresh(root, kind, key)
    if state is not None:
        deadline = time.monotonic() + 30
        while state["state"] in jobs.ACTIVE and time.monotonic() < deadline:
            time.sleep(.1)
            state = jobs.status(directory, state["job_id"])
        assert state["state"] == "ready", state.get("error")


def test_draft_dashboard_and_export_leave_saved_source_intact(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from openpyxl import load_workbook
    from reflection_engine.tests.test_saved_session_loading import create_run, hashes
    from reflection_engine.tests.test_reflection_v3_measurement import _synthetic_payload
    from reflection_engine.Reflection_engine_main.reflection_run_store import ReflectionRunStore

    root = tmp_path / "results"
    store, draft = create_run(root, (_synthetic_payload(), None))
    original = ReflectionRunStore.__init__
    monkeypatch.setattr(ReflectionRunStore, "__init__", lambda self, base_dir=None, **kw:
                        original(self, root if base_dir is None else base_dir, **kw))
    from reflection_engine.emergence_mock.dashboard.prepared import routing
    from reflection_engine.Reflection_engine_UI import current_outputs
    from unittest.mock import Mock

    monkeypatch.setattr(routing, "BASE", root)
    before = hashes(draft.run_dir)
    app = AppTest.from_file(str(UI_ROOT / "app.py"), default_timeout=30).run()
    with monkeypatch.context() as guard:
        forbidden = Mock(side_effect=AssertionError("Dashboard opened source data in the UI"))
        guard.setattr(ReflectionRunStore, "load_measurement_draft", forbidden)
        guard.setattr(ReflectionRunStore, "load_run", forbidden)
        guard.setattr(current_outputs, "current_outputs", forbidden)
        app.button(key="open_draft_one").click().run()
        app.switch_page("pages/reflection_dashboard.py").run()
        assert not app.exception and not app.error
        assert app.query_params["reflection"] == ["one"]
        wait_for_dashboard(root, "reflection", "one")
        # The worker may publish while the Streamlit status fragment is
        # requesting a rerun. A visible tab alone is not a complete render.
        deadline = time.monotonic() + 10
        while True:
            app.run()
            assert not app.exception and not app.error
            assert app.session_state["reflection_output_run"] == "one"
            links = [link.proto.label for link in app.get("page_link")]
            tabs = [tab.label for tab in app.tabs]
            if "Export" in links and "Cohorts" in tabs:
                break
            assert time.monotonic() < deadline, (links, tabs)
            time.sleep(0.1)
        forbidden.assert_not_called()
    app.switch_page("pages/3_report.py").run()
    app.text_input(key="result_export_destination").set_value(str(tmp_path)).run()
    app.button(key="generate_reflection_result").click().run()
    assert not app.exception
    exported = app.session_state["result_export_result"]
    assert len(exported.files) == 5
    assert {path.name for path in exported.files} == {
        "tasks.xlsx", "labels.xlsx", "profiles_pathways.xlsx", "chart_data.xlsx", "interactions.xlsx",
    }
    book = load_workbook(exported.directory / "chart_data.xlsx", read_only=True)
    assert any("requires finalized cohorts" in str(row) for row in book["Guide"].values)
    assert any("No computed statistical results" in str(row) for row in book["Data issues"].values)
    book.close()
    book = load_workbook(exported.directory / "labels.xlsx", read_only=True)
    rows = iter(book["Labels"].values)
    assert "answer_key" in next(rows)
    assert next(rows)
    book.close()
    assert hashes(draft.run_dir) == before


def test_empty_rules_publication_exports_its_json_without_workbooks(tmp_path, monkeypatch):
    import json
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from reflection_engine.Reflection_engine_UI import current_outputs as outputs
    from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
    from reflection_engine.tests.test_reflection_execution_resume import _payload

    api = AnalysisLaunchAPI(tmp_path)
    from reflection_engine.tests.test_analysis_launch import confirmed
    raw = json.dumps(_payload()).encode()
    launch_id = api.prepare(upload=raw, thematic=False, rules=True, design=confirmed(api, upload=raw))
    publication = dict(schema="reflection_rule_distillation_result.v1", run_id=_payload()["run_id"],
                       cards=[], decision_functions=[], coverage={"eligible": 0})
    monkeypatch.setattr(AnalysisLaunchAPI, "result", lambda self, selected, branch:
                        publication if (selected, branch) == (launch_id, "rules") else None)
    store = outputs.reflection_run_store.ReflectionRunStore(tmp_path)
    monkeypatch.setattr(outputs.reflection_run_store, "ReflectionRunStore", lambda: store)
    downloads = []
    monkeypatch.setattr(st, "download_button", lambda label, data, **kw: downloads.append(json.loads(data)))
    app = AppTest.from_file(str(UI_ROOT / "pages/3_report.py"))
    app.query_params["rules_launch"] = launch_id
    app.run()
    assert not app.exception and not app.error
    assert downloads == [publication]
    assert any("zero eligible rule cards" in item.value for item in app.caption)
    assert not any(item.label == "Export workbooks" for item in app.button)


def test_first_request_can_open_export_and_unplugs_retired_pages(monkeypatch):
    from streamlit.runtime.pages_manager import PagesManager
    from streamlit.testing.v1 import AppTest

    for path, title in [("pages/reflection_dashboard.py", "Reflection Dashboard"),
                        ("pages/3_report.py", "Export"), ("reflection_landing.py", "Start Reflection")]:
        monkeypatch.setattr(PagesManager, "uses_pages_directory", True)
        app = AppTest.from_file(str(UI_ROOT / "app.py"), default_timeout=30)
        app.switch_page(path).run()
        assert not app.exception
        assert app.title[0].value == title


def test_retired_pages_are_absent_from_the_distribution():
    retired = {"clustering_UI.py", "statistical_testing.py", "1_simulation_engine_overview.py", "2_Agent_view.py"}
    assert retired.isdisjoint(path.name for path in (UI_ROOT / "pages").glob("*.py"))
