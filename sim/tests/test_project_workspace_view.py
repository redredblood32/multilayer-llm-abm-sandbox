"""Adapter-contract tests for the Simulation Project expander boundary."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation_engine.interface_designs import project_workspace_view as pwv

INTERFACE = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


class FakeExpander:
    """Records expander kwargs; context use marks children as mounted.

    ``key`` / ``on_change`` default to None so the production fallback for
    Streamlit builds without expander callbacks (plain ``expanded=`` mounts)
    is representable.
    """

    instances: list["FakeExpander"] = []

    def __init__(self, label, *, expanded, key=None, on_change=None, kwargs=None):
        self.label = label
        self.expanded = expanded
        self.key = key
        self.on_change = on_change
        self.kwargs = kwargs
        self.children_mounted = False
        FakeExpander.instances.append(self)

    def __enter__(self):
        self.children_mounted = True
        return self

    def __exit__(self, *exc_info):
        return False


@pytest.fixture
def expander(monkeypatch):
    FakeExpander.instances = []
    monkeypatch.setattr(pwv.st, "expander", FakeExpander)
    monkeypatch.setattr(pwv.st, "session_state", {})
    return FakeExpander.instances


@pytest.fixture
def manager(monkeypatch):
    calls = []

    def record(topology_locked):
        calls.append(topology_locked)

    monkeypatch.setattr(pwv.st, "session_state", {})
    return record, calls


def test_unsupported_streamlit_keeps_production_always_mounted(expander, manager):
    render, calls = manager
    with pytest.MonkeyPatch.context() as scope:
        scope.setattr(pwv, "expander_supports_lazy_mount", lambda: False)
        pwv.render_project_expander(
            True,
            lazy=True,
            render_manager=render,
            ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
            read_run_view=lambda project_id: (_ for _ in ()).throw(AssertionError("read")),
            run_is_nonterminal=bool,
        )
    assert calls == [True]
    # Production fallback mounts the collapsed expander with its contents.
    assert len(expander) == 1
    assert expander[0].expanded is False
    assert expander[0].key is None
    assert expander[0].children_mounted is True


def test_lazy_flag_false_keeps_original_eager_mount(expander, manager):
    render, calls = manager
    pwv.render_project_expander(
        False,
        lazy=False,
        render_manager=render,
        ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
        read_run_view=lambda project_id: (_ for _ in ()).throw(AssertionError("read")),
        run_is_nonterminal=bool,
    )
    assert calls == [False]
    assert len(expander) == 1
    assert expander[0].expanded is False
    assert expander[0].key is None
    assert expander[0].children_mounted is True


def test_closed_expander_skips_display_and_syncs_worker_status(expander, manager):
    render, calls = manager
    reads = []
    pwv.st.session_state[pwv.ACTIVE_PROJECT_KEY] = "project-1"

    def read_run_view(project_id):
        reads.append(project_id)
        return None

    pwv.render_project_expander(
        False,
        lazy=True,
        render_manager=render,
        ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
        read_run_view=read_run_view,
        run_is_nonterminal=lambda view: view is not None,
    )
    assert calls == []  # collapsed display performs no manager work
    assert reads == ["project-1"]
    assert pwv.st.session_state[pwv.WORKER_ACTIVE_KEY] is False
    assert len(expander) == 1
    assert expander[0].expanded is False
    assert expander[0].key == pwv.EXPANDER_WIDGET_KEY
    assert expander[0].on_change is pwv._on_expander_toggle
    # Without a target the toggle keeps its full-app rerun.
    assert expander[0].kwargs == {"rerun_target": None}
    assert expander[0].children_mounted is False


def test_closed_expander_treats_failed_status_read_as_active(expander, manager):
    render, calls = manager

    def failing_read(project_id):
        raise RuntimeError("run store unavailable")

    pwv.st.session_state[pwv.ACTIVE_PROJECT_KEY] = "project-1"
    pwv.render_project_expander(
        False,
        lazy=True,
        render_manager=render,
        ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
        read_run_view=failing_read,
        run_is_nonterminal=bool,
    )
    assert calls == []
    assert pwv.st.session_state[pwv.WORKER_ACTIVE_KEY] is True


def test_closed_expander_initializes_missing_project_before_status_read(
    expander, manager
):
    render, calls = manager
    reads = []

    def ensure_project():
        pwv.st.session_state[pwv.ACTIVE_PROJECT_KEY] = "initialized-project"

    def read_run_view(project_id):
        reads.append(project_id)
        return None

    pwv.render_project_expander(
        False,
        lazy=True,
        render_manager=render,
        ensure_project=ensure_project,
        read_run_view=read_run_view,
        run_is_nonterminal=lambda view: view is not None,
    )
    # The default project was established first; the status read never saw
    # a missing identity, and the fresh session stays idle.
    assert reads == ["initialized-project"]
    assert pwv.st.session_state[pwv.WORKER_ACTIVE_KEY] is False
    assert calls == []


def test_ensure_failure_leaves_worker_gate_at_bootstrap_default(expander, manager):
    render, calls = manager

    def failing_ensure():
        raise RuntimeError("repository unavailable")

    pwv.render_project_expander(
        False,
        lazy=True,
        render_manager=render,
        ensure_project=failing_ensure,
        read_run_view=lambda project_id: (_ for _ in ()).throw(AssertionError("read")),
        run_is_nonterminal=bool,
    )
    assert calls == []
    # Mirrors the manager's list_projects error path: no active-run gating,
    # so the new session is not blocked.
    assert pwv.WORKER_ACTIVE_KEY not in pwv.st.session_state


def test_open_expander_mounts_manager_inside_context(expander, manager):
    render, calls = manager
    pwv.st.session_state[pwv.EXPANDER_OPEN_KEY] = True
    pwv.render_project_expander(
        True,
        lazy=True,
        render_manager=render,
        ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
        read_run_view=lambda project_id: (_ for _ in ()).throw(AssertionError("read")),
        run_is_nonterminal=bool,
    )
    assert calls == [True]
    assert len(expander) == 1
    assert expander[0].expanded is True
    assert expander[0].children_mounted is True


class Rerun(Exception):
    """Stands in for Streamlit halting the script on ``st.rerun``."""


@pytest.fixture
def reruns(monkeypatch):
    requested = []

    def rerun(*args, **kwargs):
        requested.append(kwargs.get("scope", args[0] if args else "app"))
        raise Rerun

    monkeypatch.setattr(pwv.st, "rerun", rerun)
    return requested


def test_toggle_callback_mirrors_widget_state_then_reruns(expander, reruns):
    pwv.st.session_state[pwv.EXPANDER_WIDGET_KEY] = True
    with pytest.raises(Rerun):
        pwv._on_expander_toggle()
    assert pwv.st.session_state[pwv.EXPANDER_OPEN_KEY] is True
    assert reruns == ["app"]
    pwv.st.session_state[pwv.EXPANDER_WIDGET_KEY] = False
    with pytest.raises(Rerun):
        pwv._on_expander_toggle()
    assert pwv.st.session_state[pwv.EXPANDER_OPEN_KEY] is False
    assert reruns == ["app", "app"]


def test_toggle_callback_with_target_reruns_only_that_fragment(expander, reruns):
    # The open-state mirror is written before the scoped rerun halts the
    # callback, in both directions.
    for value in (True, False):
        pwv.st.session_state[pwv.EXPANDER_WIDGET_KEY] = value
        with pytest.raises(Rerun):
            pwv._on_expander_toggle(pwv.PROJECT_PANEL_FRAGMENT_KEY)
        assert pwv.st.session_state[pwv.EXPANDER_OPEN_KEY] is value
    assert reruns == [pwv.PROJECT_PANEL_FRAGMENT_KEY] * 2


@pytest.mark.parametrize("is_open", [False, True])
def test_rerun_target_is_forwarded_to_the_toggle_callback(expander, manager, is_open):
    render, calls = manager
    pwv.st.session_state[pwv.EXPANDER_OPEN_KEY] = is_open
    pwv.st.session_state[pwv.ACTIVE_PROJECT_KEY] = "project-1"
    pwv.render_project_expander(
        False,
        lazy=True,
        render_manager=render,
        ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
        read_run_view=lambda project_id: None,
        run_is_nonterminal=bool,
        rerun_target=pwv.PROJECT_PANEL_FRAGMENT_KEY,
    )
    assert expander[0].key == pwv.EXPANDER_WIDGET_KEY
    assert expander[0].on_change is pwv._on_expander_toggle
    assert expander[0].kwargs == {"rerun_target": pwv.PROJECT_PANEL_FRAGMENT_KEY}
    assert calls == ([False] if is_open else [])


def test_rerun_target_is_ignored_by_the_unsupported_api_fallback(expander, manager):
    render, calls = manager
    with pytest.MonkeyPatch.context() as scope:
        scope.setattr(pwv, "expander_supports_lazy_mount", lambda: False)
        pwv.render_project_expander(
            True,
            lazy=True,
            render_manager=render,
            ensure_project=lambda: (_ for _ in ()).throw(AssertionError("ensure")),
            read_run_view=lambda project_id: (_ for _ in ()).throw(AssertionError("read")),
            run_is_nonterminal=bool,
            rerun_target=pwv.PROJECT_PANEL_FRAGMENT_KEY,
        )
    assert calls == [True]
    assert expander[0].key is None and expander[0].on_change is None
    assert expander[0].children_mounted is True


PENDING_KEYS = ("pending_simulation_project_switch", "pending_simulation_artifact_load")


@pytest.fixture
def scoped(monkeypatch, reruns):
    """Scoped panel with a controllable run kind and recorded contents."""

    monkeypatch.setattr(pwv.st, "session_state", {})
    monkeypatch.setattr(pwv, "_fragment_scoped_run", lambda: True)
    rendered = []

    def run(update=None):
        def contents():
            rendered.append(1)
            if update:
                pwv.st.session_state.update(update)

        pwv.render_scoped_project_panel(contents, pending_keys=PENDING_KEYS)

    return run, rendered, reruns


@pytest.mark.parametrize("pending_key", PENDING_KEYS)
def test_scoped_panel_promotes_pending_intent_before_any_widget(scoped, pending_key):
    run, rendered, reruns = scoped
    pwv.st.session_state[pending_key] = "intent"
    with pytest.raises(Rerun):
        run()
    assert rendered == []  # nothing mounted; the bootstrap consumes the intent
    assert reruns == ["app"]
    assert pwv.st.session_state[pending_key] == "intent"


def test_scoped_panel_settles_when_project_and_run_status_are_unchanged(scoped):
    run, rendered, reruns = scoped
    pwv.st.session_state.update({pwv.ACTIVE_PROJECT_KEY: "p", pwv.WORKER_ACTIVE_KEY: False})
    run({pwv.WORKER_ACTIVE_KEY: False})
    assert rendered == [1] and reruns == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({pwv.WORKER_ACTIVE_KEY: False}, {pwv.WORKER_ACTIVE_KEY: True}),  # run started / read failed
        ({pwv.WORKER_ACTIVE_KEY: True}, {pwv.WORKER_ACTIVE_KEY: False}),  # run finished
        ({pwv.ACTIVE_PROJECT_KEY: None}, {pwv.ACTIVE_PROJECT_KEY: "default"}),  # default initialized
    ],
)
def test_scoped_panel_promotes_changed_restrictions_once(scoped, before, after):
    run, rendered, reruns = scoped
    pwv.st.session_state.update({pwv.ACTIVE_PROJECT_KEY: "p", pwv.WORKER_ACTIVE_KEY: False, **before})
    with pytest.raises(Rerun):
        run(after)
    assert reruns == ["app"]
    # The follow-up render reads the already synchronized values and settles.
    run(after)
    assert reruns == ["app"] and rendered == [1, 1]


def test_repeated_failed_status_read_keeps_gating_without_a_loop(scoped):
    run, rendered, reruns = scoped
    pwv.st.session_state.update({pwv.ACTIVE_PROJECT_KEY: "p", pwv.WORKER_ACTIVE_KEY: True})
    for _ in range(3):
        run({pwv.WORKER_ACTIVE_KEY: True})
    assert reruns == [] and rendered == [1, 1, 1]
    assert pwv.st.session_state[pwv.WORKER_ACTIVE_KEY] is True


def test_full_app_run_does_not_escalate_a_status_change(scoped, monkeypatch):
    run, rendered, reruns = scoped
    monkeypatch.setattr(pwv, "_fragment_scoped_run", lambda: False)
    pwv.st.session_state.update({pwv.ACTIVE_PROJECT_KEY: None, pwv.WORKER_ACTIVE_KEY: False})
    # Every later control of a full-app run already reads the new values.
    run({pwv.ACTIVE_PROJECT_KEY: "default", pwv.WORKER_ACTIVE_KEY: True})
    assert reruns == [] and rendered == [1]


def test_save_refresh_is_consumed_once_after_render(scoped):
    run, rendered, reruns = scoped
    with pytest.raises(Rerun):
        run({pwv.PANEL_REFRESH_REQUEST_KEY: True})
    assert rendered == [1] and reruns == ["fragment"]
    assert pwv.PANEL_REFRESH_REQUEST_KEY not in pwv.st.session_state
    run()
    assert len(reruns) == 1


@pytest.mark.parametrize("change", [
    {pwv.WORKER_ACTIVE_KEY: True},
    {"pending_simulation_artifact_load": "intent"},
    {"pending_simulation_project_switch": "intent"},
])
def test_replacement_and_run_restrictions_take_priority_over_save_refresh(scoped, change):
    run, rendered, reruns = scoped
    with pytest.raises(Rerun):
        run({pwv.PANEL_REFRESH_REQUEST_KEY: True, **change})
    assert reruns == ["app"] and rendered == [1]
    assert pwv.PANEL_REFRESH_REQUEST_KEY not in pwv.st.session_state


def test_local_save_refresh_requested_during_full_run_uses_safe_app_fallback(scoped, monkeypatch):
    run, _, reruns = scoped
    monkeypatch.setattr(pwv, "_fragment_scoped_run", lambda: False)
    with pytest.raises(Rerun):
        run({pwv.PANEL_REFRESH_REQUEST_KEY: True})
    assert reruns == ["app"]


def test_publication_cache_context_follows_the_active_project(monkeypatch):
    monkeypatch.setattr(pwv.st, "session_state", {pwv.ACTIVE_PROJECT_KEY: "a"})
    cache = pwv.publication_cache()
    cache["entries"] = {"project_1": "summary"}
    assert pwv.publication_cache() is cache  # same project keeps its context
    pwv.st.session_state[pwv.ACTIVE_PROJECT_KEY] = "b"
    replaced = pwv.publication_cache()
    assert replaced == {} and replaced is not cache
    pwv.st.session_state[pwv.ACTIVE_PROJECT_KEY] = "a"
    assert pwv.publication_cache() == {}  # never another context's entries


def test_publication_refresh_request_is_consumed_once(monkeypatch):
    monkeypatch.setattr(pwv.st, "session_state", {})
    assert pwv.consume_publication_refresh() is False
    pwv.request_publication_refresh()
    assert pwv.consume_publication_refresh() is True
    assert pwv.consume_publication_refresh() is False


def test_open_state_prefers_mirror_over_widget_value(expander):
    pwv.st.session_state[pwv.EXPANDER_WIDGET_KEY] = True
    assert pwv._open_state() is True  # widget value is the initial fallback
    pwv.st.session_state[pwv.EXPANDER_OPEN_KEY] = False
    assert pwv._open_state() is False


def test_feature_detection_requires_callback_support(monkeypatch):
    def legacy_expander(label, expanded=False):
        raise AssertionError("legacy signature must not be called")

    monkeypatch.setattr(pwv.st, "expander", legacy_expander)
    assert pwv.expander_supports_lazy_mount() is False


def test_publication_token_preserves_displayed_revision_and_root_on_import(tmp_path):
    state = {pwv.ACTIVE_PROJECT_KEY: "simulation-project"}
    previous = SimpleNamespace(project_id="1", revision=1, publication_fingerprint="a" * 64)
    token = pwv.publication_selection_token(state, root=tmp_path / "original", publication=previous)
    newer = SimpleNamespace(project_id="1", revision=2, publication_fingerprint="b" * 64)
    assert pwv.publication_selection_token(state, root=tmp_path / "new", publication=newer, importing=True) == token
    refreshed = pwv.publication_selection_token(state, root=tmp_path / "new", publication=newer)
    assert refreshed["revision"] == 2 and refreshed["root"] == str(tmp_path / "new")
    state[pwv.ACTIVE_PROJECT_KEY] = "different-simulation-project"
    assert pwv.publication_selection_token(state, root=tmp_path, publication=newer, importing=True) is None


@pytest.mark.parametrize("patch", [
    {"root": None}, {"root": "relative"}, {"root": ""},
    {"revision": None}, {"revision": True}, {"revision": 0},
    {"fingerprint": None}, {"fingerprint": "A" * 64}, {"fingerprint": "a" * 64 + "\n"},
    {"simulation_project_id": None}, {"project_id": None},
])
def test_invalid_publication_tokens_never_disable_strict_selection_checks(tmp_path, patch):
    state = {pwv.ACTIVE_PROJECT_KEY: "simulation-project"}
    publication = SimpleNamespace(project_id="1", revision=1, publication_fingerprint="a" * 64)
    token = pwv.publication_selection_token(state, root=tmp_path, publication=publication)
    state[pwv.PUBLICATION_SELECTION_TOKEN_KEY] = {**token, **patch}
    assert pwv.publication_selection_token(state, root=tmp_path, publication=publication, importing=True) is None


def test_interface_mounts_the_project_expander_only_through_the_view():
    source = INTERFACE.read_text(encoding="utf-8")
    assert source.count("project_workspace_view.render_project_expander(") == 1
    # Preview routes the one shared helper through its named fragment.
    assert (
        "@st.fragment(key=project_workspace_view.PROJECT_PANEL_FRAGMENT_KEY)"
        in source
    )
    assert source.count("project_workspace_view.render_scoped_project_panel(") == 2
    assert (
        source.count("from simulation_engine.interface_designs import "
                     "project_workspace_view")
        == 1
    )
    # The production manager, dialogs and bootstrap stay in the interface
    # module; the boundary renders them through injected callables only.
    assert "def _render_simulation_project_manager(" in source
    assert "def _apply_pending_simulation_artifact_load(" in source
    assert "def _apply_pending_simulation_project_switch(" in source
    # The literal collapsed-expander mount is gone from the architecture card.
    assert 'st.expander("Simulation Project"' not in source
