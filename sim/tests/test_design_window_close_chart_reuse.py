"""Design-window Close: one-use reuse of an unchanged topology chart.

The Close button now reruns only the design-window host, with no chart
work at all (tests/test_design_window_rerun_ownership.py). The full-app
Close with one-use chart reuse remains as the legacy fallback for a page
where the host is not registered. These tests check that such a rerun may
reuse the previous chart HTML only when the complete prepared render inputs
are exactly equal, that every other render rebuilds, and that the cached
output is byte-identical to a fresh build.

Mounted checks run the production page through AppTest with the dialog
replaced by a stand-in that calls the production Close handler from the
script body. A keyed host rerun is callback-only, so the handler takes the
legacy fallback there. AppTest cannot prove native dismissal, focus or
camera behaviour (see the browser evidence in
sim/docs/design_window_close_optimisation_report.md and
sim/docs/design_window_rerun_ownership_report.md).
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import streamlit as st

from tests.fragment_app_test import FragmentAppTest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import dashboard_preview
from simulation_engine.interface_designs import dashboard_transition_view as transition
from simulation_engine.interface_designs.topology_action_transaction import LazyRollbackTransaction

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))
from cluster_visibility_benchmark import synthetic_state  # noqa: E402

CLOSE_APP = BENCHMARKS / "design_window_close_app.py"
STORE_KEY = pew.CHART_HTML_CACHE_KEY
# render_topology_chart scopes widget keys (and so the camera key) by prefix.
CAMERA_STORAGE_KEY = "interface_plotly_topology_chart:scene_camera"


# ---------------------------------------------------------------------------
# Renderer-level cache semantics
# ---------------------------------------------------------------------------


class _Calls:
    def __init__(self, monkeypatch):
        self.figures = 0
        self.html = 0
        self.normalizations = 0
        self.mounted: list[str] = []
        for name, attr in (
            ("build_topology_figure", "figures"),
            ("build_camera_persistent_plotly_html", "html"),
            ("normalize_topology_editor_state", "normalizations"),
        ):
            original = getattr(pte, name)

            def counted(*args, _original=original, _attr=attr, **kwargs):
                setattr(self, _attr, getattr(self, _attr) + 1)
                return _original(*args, **kwargs)

            monkeypatch.setattr(pte, name, counted)
        monkeypatch.setattr(pte, "_mount_camera_persistent_plotly_html", self.mounted.append)

    def reset(self):
        self.figures = self.html = self.normalizations = 0


def _render(state, store, *, allow_reuse, identity=("project", "run", "prefix")):
    reuse = pte.TopologyChartHtmlReuse(
        store=store,
        store_key=STORE_KEY,
        identity=identity,
        allow_reuse=allow_reuse,
    )
    pte.render_topology_chart(
        SimpleNamespace(session_state={}),
        state,
        key_prefix="interface_plotly_topology",
        persist_camera=True,
        show_debug_nodes=False,
        html_reuse=reuse,
    )
    return reuse.outcome


def _fresh_html(state) -> str:
    """Uncached reference: the ordinary figure and HTML for a copy of state."""

    copy = deepcopy(state)
    return pte.build_camera_persistent_plotly_html(
        pte.build_topology_figure(copy),
        storage_key=CAMERA_STORAGE_KEY,
        include_plotlyjs=True,
    )


def _base_state():
    return synthetic_state(60)


def test_unchanged_close_reuses_byte_identical_html_without_building(monkeypatch):
    state = _base_state()
    reference = _fresh_html(state)
    calls = _Calls(monkeypatch)
    store: dict = {}

    assert _render(state, store, allow_reuse=False) == "built"
    calls.reset()
    assert _render(state, store, allow_reuse=True) == "hit"

    assert calls.figures == 0 and calls.html == 0
    # Normalization (with its state repairs) still runs on the reuse path.
    assert calls.normalizations == 1
    assert calls.mounted[-1] == calls.mounted[0] == reference
    assert list(store) == [STORE_KEY]


def test_without_close_grant_every_render_rebuilds(monkeypatch):
    state = _base_state()
    calls = _Calls(monkeypatch)
    store: dict = {}
    for _ in range(3):
        assert _render(state, store, allow_reuse=False) == "built"
    assert calls.figures == calls.html == 3


def _move_tiny(state):
    node = state.layer_[0].nodes[1]
    x, y = pte.node_xy(node)
    # Below the 4-decimal rounding of topology_render_signature, no revision.
    pte.set_node_xy(node, x + 0.00001, y)


def _relabel(state):
    pte.set_node_label(state.layer_[0].nodes[1], "Renamed resident")


def _deactivate(state):
    layer = state.layer_[0]
    layer.node_form[layer.nodes[1].id]["element_active"] = False


def _reselect(state):
    state.selected_element_id = "agent-00002"


def _hide_layer(state):
    state.visible_layer_ids.discard(2)
    pte.touch_topology(state)


def _collapse_cluster(state):
    state.collapsed_by_layer[1] = {"cluster-00001"}
    pte.touch_topology(state)


def _change_membership(state):
    layer = state.layer_[0]
    layer.cluster_membership["cluster-00001"].discard("agent-00002")
    state.collapsed_by_layer[1] = {"cluster-00001"}
    pte.touch_topology(state)


def _add_edge(state):
    layer = state.layer_[0]
    layer.edges.append(pte.make_edge("agent-00001", "agent-00010", pte.EDGE_WITHIN_LAYER))


def _remove_edge(state):
    layer = state.layer_[0]
    layer.edges = [edge for edge in layer.edges if pte.edge_kind(edge) != pte.EDGE_WITHIN_LAYER][:]


def _reorder_nodes(state):
    layer = state.layer_[0]
    layer.nodes[1], layer.nodes[2] = layer.nodes[2], layer.nodes[1]


def _add_empty_layer(state):
    state.layer_.append(pte.layer_container(layer_id=6, layer_key="layer_6", layer_label="Empty"))
    state.visible_layer_ids.add(6)


def _revision_only(state):
    pte.touch_topology(state)


def _reverse_layer_list(state):
    # Planes render in sorted id order, but edge traces follow layer order.
    state.layer_.reverse()


CHANGES = [
    _move_tiny, _relabel, _deactivate, _reselect, _hide_layer, _collapse_cluster,
    _change_membership, _add_edge, _remove_edge, _reorder_nodes, _add_empty_layer,
    _revision_only, _reverse_layer_list,
]


@pytest.mark.parametrize("change", CHANGES, ids=lambda fn: fn.__name__.strip("_"))
def test_any_render_input_change_misses_and_matches_fresh_build(monkeypatch, change):
    state = _base_state()
    store: dict = {}
    calls = _Calls(monkeypatch)
    _render(state, store, allow_reuse=False)
    before = calls.mounted[-1]

    change(state)
    reference = _fresh_html(state)
    assert reference != before, "fixture change must alter the chart"

    calls.reset()
    assert _render(state, store, allow_reuse=True) == "miss"
    assert calls.figures == calls.html == 1
    assert calls.mounted[-1] == reference
    # The replacement is published; an immediate second Close would hit.
    assert store[STORE_KEY].html == reference
    assert _render(state, store, allow_reuse=True) == "hit"


@pytest.mark.parametrize(
    "entry",
    [None, "junk", {"key": (), "html": "x"}, pte.TopologyChartHtmlCacheEntry((), 42)],
    ids=["missing", "string", "dict", "non_string_html"],
)
def test_empty_or_invalid_entry_rebuilds_and_replaces(monkeypatch, entry):
    state = _base_state()
    store = {} if entry is None else {STORE_KEY: entry}
    calls = _Calls(monkeypatch)
    assert _render(state, store, allow_reuse=True) == "miss"
    assert calls.figures == 1
    assert isinstance(store[STORE_KEY], pte.TopologyChartHtmlCacheEntry)
    assert store[STORE_KEY].html == _fresh_html(state)


def test_identity_and_renderer_changes_miss(monkeypatch):
    state = _base_state()
    store: dict = {}
    _Calls(monkeypatch)
    _render(state, store, allow_reuse=False)
    assert _render(state, store, allow_reuse=True, identity=("project", "other-run", "prefix")) == "miss"
    assert _render(state, store, allow_reuse=True, identity=("project", "other-run", "prefix")) == "hit"
    monkeypatch.setattr(pte, "_RENDERER_FINGERPRINT", ("different renderer",))
    assert _render(state, store, allow_reuse=True, identity=("project", "other-run", "prefix")) == "miss"


def test_renderer_failure_is_never_hidden_by_stale_output(monkeypatch):
    state = _base_state()
    store: dict = {}
    calls = _Calls(monkeypatch)
    _render(state, store, allow_reuse=False)
    old_entry = store[STORE_KEY]
    mounted_before = len(calls.mounted)

    _relabel(state)

    def broken(*args, **kwargs):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr(pte, "build_camera_persistent_plotly_html", broken)
    with pytest.raises(RuntimeError, match="renderer failed"):
        _render(state, store, allow_reuse=True)
    assert len(calls.mounted) == mounted_before
    # Nothing new was published; the old entry cannot match the new inputs.
    assert store[STORE_KEY] is old_entry
    assert old_entry.key != pte.topology_chart_html_cache_key(
        pte.prepare_topology_render_inputs(state),
        storage_key=CAMERA_STORAGE_KEY,
        identity=("project", "run", "prefix"),
    )


def test_entry_retains_only_figure_text_around_the_shared_bundle(monkeypatch):
    state = _base_state()
    store: dict = {}
    calls = _Calls(monkeypatch)
    _render(state, store, allow_reuse=False)
    entry = store[STORE_KEY]
    bundle = pte._plotly_js_bundle()
    assert entry.html_tail is not None
    assert bundle not in entry.html_head and bundle not in entry.html_tail
    assert entry.html == calls.mounted[-1]
    # Without the bundle (or with a changed one) the HTML is kept whole.
    whole = pte.TopologyChartHtmlCacheEntry.from_html((), "<html>no bundle</html>")
    assert (whole.html_head, whole.html_tail, whole.html) == ("<html>no bundle</html>", None, "<html>no bundle</html>")


def test_cached_html_reads_the_stored_camera_when_mounted(monkeypatch):
    state = _base_state()
    store: dict = {}
    _Calls(monkeypatch)
    _render(state, store, allow_reuse=False)
    html = store[STORE_KEY].html
    # The camera is read from browser storage at mount time; the server-side
    # HTML only carries the default camera and the storage key.
    assert "const storedCamera = readStoredCamera(storage);" in html
    assert pte._safe_js_literal(CAMERA_STORAGE_KEY) in html


def test_prepared_inputs_hold_no_mutable_model_references():
    inputs = pte.prepare_topology_render_inputs(_base_state())
    hash(inputs)  # fully immutable: every field is hashable
    copy = pte.prepare_topology_render_inputs(_base_state())
    assert inputs == copy


# ---------------------------------------------------------------------------
# One-use grant lifecycle
# ---------------------------------------------------------------------------


def test_close_grant_is_scoped_to_exactly_one_full_run():
    session: dict = {}
    pew.request_close_chart_reuse(session)
    pew.begin_full_app_render(session)
    assert pew.consume_close_chart_reuse(session) is True
    assert pew.consume_close_chart_reuse(session) is False

    # An unconsumed grant never survives into the next full run.
    pew.request_close_chart_reuse(session)
    pew.begin_full_app_render(session)
    pew.begin_full_app_render(session)
    assert pew.consume_close_chart_reuse(session) is False

    session[STORE_KEY] = "entry"
    pew.request_close_chart_reuse(session)
    pew.discard_chart_html_cache(session)
    assert session == {}


def test_generation_replacement_drops_cache_and_grant():
    session = {
        "active_simulation_project_id": "p1",
        "active_run_id": None,
        STORE_KEY: "entry",
        pew.CLOSE_CHART_REUSE_KEY: True,
        pew.CLOSE_CHART_REUSE_GRANT_KEY: True,
    }
    dashboard_preview.reconcile_draft_generation(session)
    session["active_simulation_project_id"] = "p2"
    dashboard_preview.reconcile_draft_generation(session)
    assert STORE_KEY not in session
    assert pew.CLOSE_CHART_REUSE_KEY not in session
    assert pew.CLOSE_CHART_REUSE_GRANT_KEY not in session


# ---------------------------------------------------------------------------
# Production page: the legacy fallback Close through the real handler
# ---------------------------------------------------------------------------


class _Window:
    """Dialog stand-in: renders nothing; on request runs edits, then Close."""

    def __init__(self):
        self.calls = 0
        self.pending = None

    def close_after(self, edit=None):
        self.pending = edit or (lambda namespace: None)
        self.close = True

    def edit_only(self, edit):
        self.pending = edit
        self.close = False

    def __call__(self, *, context, render_content, on_close):
        self.calls += 1
        edit, self.pending = self.pending, None
        if edit is None:
            return
        edit(on_close.__globals__)
        if self.close:
            on_close()


class _Probe:
    def __init__(self, monkeypatch):
        self.outcomes: list[str] = []
        self.mounted: list[str] = []
        self.commits = 0
        self.figures = 0
        original_render = pte._render_reusable_topology_chart

        def render(state, inputs, reuse):
            original_render(state, inputs, reuse)
            self.outcomes.append(reuse.outcome)

        monkeypatch.setattr(pte, "_render_reusable_topology_chart", render)
        original_mount = pte._mount_camera_persistent_plotly_html

        def mount(html):
            self.mounted.append(html)
            original_mount(html)

        monkeypatch.setattr(pte, "_mount_camera_persistent_plotly_html", mount)
        original_commit = LazyRollbackTransaction.commit

        def commit(*args, **kwargs):
            self.commits += 1
            return original_commit(*args, **kwargs)

        monkeypatch.setattr(LazyRollbackTransaction, "commit", commit)
        original_figure = pte.build_topology_figure

        def figure(*args, **kwargs):
            self.figures += 1
            return original_figure(*args, **kwargs)

        monkeypatch.setattr(pte, "build_topology_figure", figure)


@pytest.fixture
def page(monkeypatch):
    window = _Window()
    probe = _Probe(monkeypatch)
    monkeypatch.setattr(pew, "element_window", window)
    with tempfile.TemporaryDirectory() as directory:
        with patch.dict(os.environ, {
            "DESIGN_CLOSE_AGENTS": "40",
            "PRE_SIMULATION_PROJECT_ROOT": directory + "/projects",
            "SIMULATION_ARTIFACT_RUNTIME_ROOT": directory + "/artifacts",
            "MPLCONFIGDIR": directory + "/matplotlib",
            "DESIGN_CLOSE_STATIC": "0",
        }):
            app = FragmentAppTest.from_file(CLOSE_APP, default_timeout=120).run(timeout=120)
            assert not app.exception, str(app.exception)
            yield SimpleNamespace(app=app, window=window, probe=probe)


def _open(page):
    pew.open_element_window(page.app.session_state)
    page.app.run(timeout=120)
    assert not page.app.exception, str(page.app.exception)
    assert page.window.calls >= 1


def _close(page, edit=None):
    page.window.close_after(edit)
    runs = page.app.session_state["design_close_full_runs"]
    page.probe.outcomes.clear()
    page.probe.figures = 0
    page.app.run(timeout=120)
    assert not page.app.exception, str(page.app.exception)
    # The click run plus exactly one full-app rerun; no rerun loop.
    assert page.app.session_state["design_close_full_runs"] == runs + 2
    assert pew.window_requested(page.app.session_state) is False
    assert pew.CLOSE_CHART_REUSE_KEY not in page.app.session_state
    assert pew.CLOSE_CHART_REUSE_GRANT_KEY not in page.app.session_state
    _assert_no_loader_left(page)


def _assert_no_loader_left(page):
    for key in (transition.STATE_KEY, transition.REPLACEMENT_KEY, transition.FAILURE_KEY):
        assert key not in page.app.session_state
    bodies = [str(item.proto.body) for item in page.app.get("html")]
    assert not [body for body in bodies if transition.LOADING_TEXT in body
                or transition.REPLACING_CLASS in body]


def _plotly_state(page):
    return page.app.session_state["interface_plotly_topology_state"]


def _selected(page):
    return page.app.session_state["element_settings_selected_element_id"]


def test_page_unchanged_close_reuses_chart_and_stays_closed(page):
    _open(page)
    before_html = page.probe.mounted[-1]
    calls = page.window.calls
    _close(page)
    assert page.probe.outcomes == ["hit"]
    assert page.probe.figures == 0
    assert page.probe.mounted[-1] == before_html == _fresh_html(_plotly_state(page))
    assert page.window.calls == calls + 1  # only the click run showed it

    # The next unrelated action never reopens the window or reuses.
    page.app.run(timeout=120)
    assert pew.window_requested(page.app.session_state) is False
    assert page.window.calls == calls + 1
    assert page.probe.outcomes[-1] == "built"


def test_page_close_keeps_unsaved_drafts_selection_and_receipts(page):
    _open(page)
    element_id = _selected(page)
    receipts_key = "element_settings_save_receipts"
    receipts = deepcopy(page.app.session_state[receipts_key]) if receipts_key in page.app.session_state else None
    commits = page.probe.commits

    def edit(namespace):
        pew.stage_runtime_input(page.app.session_state, element_id, "memory_token_limit", 4321)
        page.app.session_state["element_identity_label_draft_probe"] = "Unsaved label"

    _close(page, edit)
    assert page.probe.outcomes == ["hit"]
    assert page.probe.commits == commits  # Close commits nothing
    assert pew.load_runtime_draft(page.app.session_state, element_id) == {"memory_token_limit": 4321}
    assert page.app.session_state["element_identity_label_draft_probe"] == "Unsaved label"
    assert _selected(page) == element_id
    if receipts is not None:
        assert page.app.session_state[receipts_key] == receipts

    # Reopening the same element finds the same drafts.
    _open(page)
    assert pew.load_runtime_draft(page.app.session_state, element_id) == {"memory_token_limit": 4321}


def test_page_close_after_save_shows_saved_chart_immediately(page):
    _open(page)
    element_id = _selected(page)
    stale_html = page.probe.mounted[-1]
    saved = {}

    def save(namespace):
        namespace["_save_element_settings_transaction"](
            element_id, {"element_active": False}, field_names={"element_active"},
        )
        saved["commits"] = page.probe.commits

    _close(page, save)
    assert page.probe.outcomes == ["miss"]
    assert page.probe.commits == saved["commits"]  # nothing beyond the save
    assert page.probe.mounted[-1] != stale_html
    assert page.probe.mounted[-1] == _fresh_html(_plotly_state(page))
    assert "rgba(47,128,237,0.32)" in page.probe.mounted[-1]  # inactive marker


def test_page_close_after_save_with_its_own_full_rerun_reuses(page):
    """Window saves already refresh the page (and chart) behind the window."""

    _open(page)
    element_id = _selected(page)

    def save(namespace):
        namespace["_save_element_settings_transaction"](
            element_id, {"element_active": False}, field_names={"element_active"},
        )

    page.window.edit_only(save)
    page.probe.outcomes.clear()
    page.app.run(timeout=120)
    assert page.probe.outcomes == ["built"]
    saved_html = page.probe.mounted[-1]
    _close(page)
    assert page.probe.outcomes == ["hit"]
    assert page.probe.mounted[-1] == saved_html == _fresh_html(_plotly_state(page))


def test_page_close_after_cluster_wide_propagation(page):
    _open(page)

    def save_cluster(namespace):
        namespace["_save_element_settings_transaction"](
            "cluster-00001", {"element_active": False}, field_names={"element_active"},
        )

    _close(page, save_cluster)
    assert page.probe.outcomes == ["miss"]
    assert page.probe.mounted[-1] == _fresh_html(_plotly_state(page))


def test_page_close_after_failed_save_reuses_unchanged_chart(page):
    _open(page)
    before_html = page.probe.mounted[-1]
    errors = []

    def failing_save(namespace):
        try:
            namespace["_save_element_settings_transaction"](
                "agent-missing", {"element_active": False}, field_names={"element_active"},
            )
        except Exception as exc:  # the window shows this; canonical state is untouched
            errors.append(exc)

    _close(page, failing_save)
    assert errors
    assert page.probe.outcomes == ["hit"]
    assert page.probe.mounted[-1] == before_html == _fresh_html(_plotly_state(page))


def test_page_close_after_deletion_removes_node_from_chart(page):
    _open(page)

    def delete(namespace):
        namespace["_commit_topology_state_transaction"](
            lambda candidate: pte.remove_node_cascade(candidate, "agent-00005")
        )

    _close(page, delete)
    assert page.probe.outcomes == ["miss"]
    assert "agent-00005" not in page.probe.mounted[-1]
    assert page.probe.mounted[-1] == _fresh_html(_plotly_state(page))


def test_page_stale_target_closes_without_a_grant(page):
    _open(page)
    calls = page.window.calls
    page.app.session_state["element_settings_selected_element_id"] = "deleted_agent"
    page.app.run(timeout=120)
    assert pew.window_requested(page.app.session_state) is False
    assert page.window.calls == calls
    assert "hit" not in page.probe.outcomes


def test_page_close_in_sequence_view_consumes_grant(page):
    _open(page)
    page.app.session_state["topology_sequence_diagram_view"] = True
    page.app.run(timeout=120)
    page.probe.outcomes.clear()
    _close(page)
    assert page.probe.outcomes == []  # no Plotly chart mounted
    page.app.session_state["topology_sequence_diagram_view"] = False
    page.app.run(timeout=120)
    assert page.probe.outcomes == ["built"]


def test_page_pending_artifact_load_discards_cache(page):
    _open(page)
    assert STORE_KEY in page.app.session_state
    pew.request_close_chart_reuse(page.app.session_state)
    # An invalid deferred load still counts as a replacement attempt.
    page.app.session_state["pending_simulation_artifact_load"] = {"project_id": "none", "artifact": None}
    page.probe.outcomes.clear()
    page.app.run(timeout=120)
    assert page.probe.outcomes == ["built"]


def test_page_run_replacement_never_reuses(page):
    _open(page)
    page.window.close_after()
    page.app.session_state["active_run_id"] = "replacement-run"
    page.probe.outcomes.clear()
    page.app.run(timeout=120)
    assert "hit" not in page.probe.outcomes
    # The replacement supersedes the Close cover; neither is left behind.
    _assert_no_loader_left(page)


def test_page_rapid_close_and_other_element(page):
    _open(page)
    # A duplicated request (double click) still yields one reuse.
    pew.request_close_chart_reuse(page.app.session_state)
    _close(page)
    assert page.probe.outcomes == ["hit"]
    page.app.run(timeout=120)
    assert page.probe.outcomes[-1] == "built"

    # Opening a different element afterwards works normally.
    plotly_state = _plotly_state(page)
    plotly_state.selected_element_id = "agent-00003"
    pte.touch_topology(plotly_state)
    page.app.session_state["element_settings_selected_element_id"] = "agent-00003"
    _open(page)
    assert _selected(page) == "agent-00003"
    _close(page)
    assert page.probe.outcomes == ["hit"]
    assert page.probe.mounted[-1] == _fresh_html(_plotly_state(page))
    assert _plotly_state(page).selected_element_id == "agent-00003"


def test_page_repeated_open_close_keeps_one_entry(page):
    element_id = _selected(page)
    pew.stage_runtime_input(page.app.session_state, element_id, "memory_token_limit", 777)
    for _ in range(100):
        _open(page)
        _close(page)
        assert page.probe.outcomes == ["hit"]
        cache_keys = [
            key for key in page.app.session_state.filtered_state
            if "chart_html_cache" in str(key)
        ]
        assert cache_keys == [STORE_KEY]
        assert transition.SEQUENCE_KEY in page.app.session_state
    assert pew.load_runtime_draft(page.app.session_state, element_id) == {"memory_token_limit": 777}


# ---------------------------------------------------------------------------
# Close returns beneath the shared loader (a presentation transition only)
# ---------------------------------------------------------------------------


@pytest.fixture
def loader_spy(monkeypatch):
    calls = {"requests": [], "signals": [], "replacements": 0, "phases": []}
    request_close, signal = transition.request_close, transition.signal_replacement
    request_replacement = transition.request_replacement
    render_destination = dashboard_preview._render_destination

    def recorded_close(state, route):
        calls["requests"].append(tuple(route))
        return request_close(state, route)

    def recorded_signal(slot, **kwargs):
        calls["signals"].append(kwargs.get("popup", False))
        signal(slot, **kwargs)

    def recorded_replacement(state):
        calls["replacements"] += 1
        request_replacement(state)

    def recorded_destination(**kwargs):
        pending = st.session_state.get(transition.STATE_KEY) or {}
        calls["phases"].append((pending.get("kind"), pending.get("phase")))
        render_destination(**kwargs)

    monkeypatch.setattr(transition, "request_close", recorded_close)
    monkeypatch.setattr(transition, "signal_replacement", recorded_signal)
    monkeypatch.setattr(transition, "request_replacement", recorded_replacement)
    monkeypatch.setattr(dashboard_preview, "_render_destination", recorded_destination)
    return calls


def test_page_close_returns_beneath_the_shared_loader(page, loader_spy):
    _open(page)
    state = page.app.session_state
    generation = (state["active_simulation_project_id"], state["active_run_id"])
    route = (state[dashboard_preview.VIEW_KEY], None)
    loader_spy["phases"].clear()
    _close(page)
    assert loader_spy["requests"] == [route]
    # Bridged by the bootstrap slot until the workspace cover arrives.
    assert loader_spy["signals"] == [False]
    assert loader_spy["phases"] == [(transition.CLOSE_KIND, "rendering")]
    # Not a replacement: same generation, valid cache reused, no restore.
    assert loader_spy["replacements"] == 0
    assert (state["active_simulation_project_id"], state["active_run_id"]) == generation
    assert page.probe.outcomes == ["hit"] and page.probe.figures == 0
    assert state[dashboard_preview.VIEW_KEY] == route[0]

    # The next ordinary run is not covered.
    loader_spy["phases"].clear()
    page.app.run(timeout=120)
    assert loader_spy["phases"] == [(None, None)]
    assert loader_spy["signals"] == [False]


def test_page_close_failure_releases_the_cover(page, loader_spy, monkeypatch):
    _open(page)
    render_destination = dashboard_preview._render_destination
    failures = []

    def failing(**kwargs):
        if not failures:
            failures.append(True)
            raise RuntimeError("fixture return-render failure")
        render_destination(**kwargs)

    monkeypatch.setattr(dashboard_preview, "_render_destination", failing)
    page.window.close_after()
    page.app.run(timeout=120)
    state = page.app.session_state
    assert failures and not pew.window_requested(state)
    # The existing failure panel replaces the cover; Try again re-renders.
    assert transition.STATE_KEY not in state and state[transition.FAILURE_KEY]
    assert not [item for item in page.app.get("html")
                if transition.LOADING_TEXT in str(item.proto.body)]
    page.app.button(key="dashboard_transition_retry").click().run(timeout=120)
    _assert_no_loader_left(page)
