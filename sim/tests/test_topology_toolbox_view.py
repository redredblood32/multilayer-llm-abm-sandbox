"""Step 3 tests for the topology toolbox presentation adapter.

These tests cover only the mounted delegation contract: exact toolbox
arguments and pinned production mount options, identity forwarding of
action hooks and nested fragment renderers, disabled-state forwarding,
and fragment-level evidence that staging does not build the canvas while
the existing commit path updates canonical state and rerenders the
surrounding view. Toolbox editing algorithms, rollback and hydration
remain covered by the existing production suites (toolbox data-flow
parity, topology action transaction, visibility snapshot, layer
duplication) and are deliberately not re-implemented here.

The Tier 1 loading-cover contract is verified on the same production
page: heavy structural actions paint the shared workspace cover before
their rollback snapshot or first mutation and carry it through the
committed rebuild, while staging inputs and single-node additions never
signal a cover, and failed, rejected or no-change outcomes clear it.
"""

from __future__ import annotations

import inspect
from copy import deepcopy
from pathlib import Path

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import dashboard_transition_view as transition
from simulation_engine.interface_designs import topology_canvas_view as tcv
from simulation_engine.interface_designs import topology_toolbox_view as ttv
from simulation_engine.interface_designs.topology_action_transaction import (
    _NO_SNAPSHOT,
    LazyRollbackTransaction,
)
from tests.fragment_app_test import FragmentAppTest
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot


INTERFACE = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)
PREFIX = "interface_plotly_topology_"


class _RecordingSlot:
    """Fake bridge slot recording what the cover paints or clears."""

    def __init__(self):
        self.writes = []

    def html(self, body):
        self.writes.append(("html", body))

    def empty(self):
        self.writes.append(("empty", None))


def button(app, label):
    return next(item for item in app.button if item.label == label)


def snapshot(app):
    return canonical_toolbox_snapshot(
        deepcopy(app.session_state[PREFIX + "state"])
    )


def _markers(app):
    """Bridge markers still present in the retained DOM deltas."""
    return [
        item
        for item in app.get("html")
        if transition.REPLACING_CLASS in str(item.proto.body)
    ]


def _cover_calls(spy):
    """The spy's tracked counters, without its recording hook."""
    return {"signals": list(spy["signals"]), "replacements": spy["replacements"]}


@pytest.fixture
def cover_spy(monkeypatch):
    """Record every cover signal and workspace-replacement request.

    ``record_signal`` lets a test wrap the signal (e.g. to order it against
    the rollback snapshot) while the spy keeps recording.
    """
    calls = {"signals": [], "replacements": 0}
    signal = transition.signal_replacement
    request_replacement = transition.request_replacement

    def recorded_signal(slot, **kwargs):
        calls["signals"].append(kwargs.get("popup", False))
        return signal(slot, **kwargs)

    def recorded_request(state):
        calls["replacements"] += 1
        return request_replacement(state)

    monkeypatch.setattr(transition, "signal_replacement", recorded_signal)
    monkeypatch.setattr(transition, "request_replacement", recorded_request)
    calls["record_signal"] = recorded_signal
    return calls


# ---------------------------------------------------------------------------
# Adapter delegation contract
# ---------------------------------------------------------------------------


def test_toolbox_delegation_uses_exact_mounted_arguments(monkeypatch):
    calls = []
    sentinel = object()

    def record_renderer(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(ttv, "render_topology_toolbox", record_renderer)
    fake_st = object()
    state = pte.build_empty_topology_state()
    hooks = object()
    renderers = tuple(object() for _ in range(4))

    returned = ttv.render_embedded_topology_toolbox(
        fake_st,
        state,
        disabled=True,
        action_hooks=hooks,
        action_cover=None,
        visibility_renderer=renderers[0],
        edge_action_renderer=renderers[1],
        removal_action_renderer=renderers[2],
        layer_action_renderer=renderers[3],
    )

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (fake_st, state)
    assert kwargs == {
        "key_prefix": ttv.PRODUCTION_TOPOLOGY_KEY_PREFIX,
        "disabled": True,
        "show_reset": False,
        "show_debug_edges": False,
        "show_add_layer": True,
        "action_hooks": hooks,
        "action_cover": None,
        "cluster_visibility_callback": None,
        "full_rerun_on_view_change": True,
        "visibility_renderer": renderers[0],
        "edge_action_renderer": renderers[1],
        "removal_action_renderer": renderers[2],
        "layer_action_renderer": renderers[3],
    }
    assert ttv.PRODUCTION_TOPOLOGY_KEY_PREFIX == "interface_plotly_topology"
    assert returned is sentinel


def test_adapter_signature_pins_production_mount_options():
    signature = inspect.signature(ttv.render_embedded_topology_toolbox)
    assert (
        signature.parameters["key_prefix"].default
        is ttv.PRODUCTION_TOPOLOGY_KEY_PREFIX
    )
    assert signature.parameters["disabled"].default is False
    assert signature.parameters["show_reset"].default is False
    assert signature.parameters["show_debug_edges"].default is False
    assert (
        signature.parameters["full_rerun_on_view_change"].default is True
    )
    assert signature.parameters["action_hooks"].default is None
    assert signature.parameters["action_cover"].default is None
    for name in (
        "visibility_renderer",
        "edge_action_renderer",
        "removal_action_renderer",
        "layer_action_renderer",
    ):
        assert signature.parameters[name].default is None


@pytest.mark.parametrize("disabled", [True, False])
def test_adapter_forwards_disabled_state_and_return_identity(
    monkeypatch,
    disabled,
):
    recorded_kwargs = {}

    def record_renderer(st, state, **kwargs):
        recorded_kwargs.update(kwargs)
        return state

    monkeypatch.setattr(ttv, "render_topology_toolbox", record_renderer)
    state = pte.build_empty_topology_state()

    returned = ttv.render_embedded_topology_toolbox(
        object(),
        state,
        disabled=disabled,
    )

    assert recorded_kwargs["disabled"] is disabled
    assert returned is state


def test_interface_delegates_toolbox_only_through_view_module():
    source = INTERFACE.read_text(encoding="utf-8")

    assert (
        "from simulation_engine.interface_designs import "
        "topology_toolbox_view" in source
    )
    assert "pte.render_topology_toolbox(" not in source
    body = source.split("def _render_embedded_plotly_toolbox", 1)[1].split(
        "\ndef ",
        1,
    )[0]
    assert (
        "topology_toolbox_view.render_embedded_topology_toolbox(" in body
    )
    # Original and Preview shells both reach the same imported component
    # through the single Toolbox card mount.
    assert "def _render_topology_toolbox_card" in source
    assert "toolbox=_render_topology_toolbox_card" in source


# ---------------------------------------------------------------------------
# Fragment-level evidence on the real production page
# ---------------------------------------------------------------------------


@pytest.fixture
def toolbox_app(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects")
    )
    monkeypatch.setenv(
        "SIMULATION_ARTIFACT_RUNTIME_ROOT", str(tmp_path / "artifacts")
    )
    canvas_builds = []
    render = tcv.render_topology_chart

    def counted(*args, **kwargs):
        canvas_builds.append(1)
        return render(*args, **kwargs)

    monkeypatch.setattr(tcv, "render_topology_chart", counted)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.session_state["simulation_preview_static_chart"] = False
    app.run()
    for label in (
        "Add Layer",
        "Add Agent Node",
        "Add Agent Node",
        "Add Layer",
    ):
        button(app, label).click().run()
        assert not app.exception
    return app, canvas_builds


def test_production_mount_delegates_with_identity_of_interface_fragments(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv(
        "PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects")
    )
    monkeypatch.setenv(
        "SIMULATION_ARTIFACT_RUNTIME_ROOT", str(tmp_path / "artifacts")
    )
    real_render = ttv.render_embedded_topology_toolbox
    recorded = []

    def recording(st, state, **kwargs):
        recorded.append(dict(kwargs))
        return real_render(st, state, **kwargs)

    monkeypatch.setattr(
        ttv, "render_embedded_topology_toolbox", recording
    )
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.session_state["simulation_preview_static_chart"] = False
    # Empty project: only the interface-owned Add Layer path runs; the
    # adapter is not mounted until source layers exist.
    assert recorded == []
    app.run()
    assert recorded == []
    button(app, "Add Layer").click().run()
    assert not app.exception
    button(app, "Add Agent Node").click().run()
    assert not app.exception
    assert len(recorded) >= 2

    kwargs = recorded[-1]
    assert kwargs["key_prefix"] == "interface_plotly_topology"
    assert kwargs["show_reset"] is False
    assert kwargs["show_debug_edges"] is False
    assert kwargs["full_rerun_on_view_change"] is True
    assert kwargs["disabled"] is False
    assert kwargs["visibility_renderer"].__name__ == (
        "_mount_embedded_plotly_visibility_actions"
    )
    assert kwargs["edge_action_renderer"].__name__ == (
        "_mount_embedded_plotly_edge_actions"
    )
    assert kwargs["removal_action_renderer"].__name__ == (
        "_mount_embedded_plotly_removal_actions"
    )
    assert kwargs["layer_action_renderer"].__name__ == (
        "_mount_embedded_plotly_layer_actions"
    )
    hooks = kwargs["action_hooks"]
    assert callable(hooks.begin)
    assert callable(hooks.commit)
    assert callable(hooks.rollback)

    app.session_state["is_network_locked"] = True
    app.run()
    assert recorded[-1]["disabled"] is True
    assert button(app, "Add Agent Node").disabled


def test_staging_fragments_do_not_build_canvas_or_mutate_canonical_state(
    toolbox_app, cover_spy,
):
    app, canvas_builds = toolbox_app
    state = app.session_state[PREFIX + "state"]
    source, target = sorted(state.agent_descriptors)
    before = snapshot(app)
    count = len(canvas_builds)

    for suffix, value in (
        ("visible_layers_widget", [1]),
        ("edge_sources", [source]),
        ("edge_targets", [target]),
        ("remove_elements", [target]),
        ("layer_action_layers", [1]),
    ):
        app.multiselect(key=PREFIX + suffix).set_value(value).run()
        assert not app.exception, suffix
        assert len(canvas_builds) == count, suffix
        assert snapshot(app) == before, suffix
    # Staging a selection never signals the loading cover.
    assert _cover_calls(cover_spy) == {"signals": [], "replacements": 0}


def test_commit_path_updates_canonical_state_and_surrounding_render(
    toolbox_app,
):
    app, canvas_builds = toolbox_app
    state = app.session_state[PREFIX + "state"]
    source, target = sorted(state.agent_descriptors)
    count = len(canvas_builds)

    # Directed-edge batch: staging is canvas-free, commit builds once.
    app.multiselect(key=PREFIX + "edge_sources").set_value([source]).run()
    app.multiselect(key=PREFIX + "edge_targets").set_value([target]).run()
    assert len(canvas_builds) == count
    button(app, "Add Directed Edges").click().run()
    assert not app.exception
    assert len(canvas_builds) == count + 1
    state = app.session_state[PREFIX + "state"]
    assert pte.edge_exists(state, source, target)
    count = len(canvas_builds)

    # Directed-edge removal commit.
    app.multiselect(key=PREFIX + "remove_edges").set_value(
        [f"{source}->{target}"]
    ).run()
    assert len(canvas_builds) == count
    button(app, "Remove Selected Edges").click().run()
    assert not app.exception
    assert len(canvas_builds) == count + 1
    state = app.session_state[PREFIX + "state"]
    assert not pte.edge_exists(state, source, target)
    count = len(canvas_builds)

    # Visibility commit remains available and rebuilds the surrounding view.
    app.multiselect(key=PREFIX + "visible_layers_widget").set_value([1]).run()
    assert len(canvas_builds) == count
    button(app, "Apply Visible Layers").click().run()
    assert not app.exception
    assert len(canvas_builds) == count + 1
    assert app.session_state[PREFIX + "state"].visible_layer_ids == {1}


# ---------------------------------------------------------------------------
# Tier 1 loading cover on heavy structural actions
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_preview_app(tmp_path, monkeypatch):
    """Empty Preview workspace, interactive canvas, no dispatch."""
    monkeypatch.setenv(
        "PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects")
    )
    monkeypatch.setenv(
        "SIMULATION_ARTIFACT_RUNTIME_ROOT", str(tmp_path / "artifacts")
    )
    import streamlit as st

    monkeypatch.setattr(st, "toast", lambda *a, **k: None)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.session_state["simulation_preview_static_chart"] = False
    app.run()
    assert not app.exception
    return app


def test_duplicate_layers_covers_before_the_rollback_snapshot_and_carries(
    toolbox_app, cover_spy, monkeypatch,
):
    app, canvas_builds = toolbox_app
    order = []
    begin = LazyRollbackTransaction.begin

    def ordered_signal(slot, **kwargs):
        order.append("cover")
        return cover_spy["record_signal"](slot, **kwargs)

    def ordered_begin(self):
        order.append("snapshot")
        return begin(self)

    monkeypatch.setattr(transition, "signal_replacement", ordered_signal)
    monkeypatch.setattr(LazyRollbackTransaction, "begin", ordered_begin)
    layer_count = len(app.session_state[PREFIX + "state"].layer_)

    app.multiselect(key=PREFIX + "layer_action_layers").set_value([1]).run()
    assert not app.exception and order == []
    button(app, "Duplicate Layers").click().run()
    assert not app.exception

    # The cover paints before the rollback snapshot starts; the marker sent
    # in the fragment bridges the click run, and the committed rebuild is
    # requested as a covered workspace replacement.
    assert order[:2] == ["cover", "snapshot"]
    assert cover_spy["signals"] == [False, False]
    assert cover_spy["replacements"] == 1
    assert len(app.session_state[PREFIX + "state"].layer_) == layer_count + 1
    # The replacement is consumed by the covered rebuild; no marker or
    # request survives it.
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert transition.STATE_KEY not in app.session_state
    assert _markers(app) == []


def test_duplicate_layers_failure_clears_the_cover_and_keeps_the_notice(
    toolbox_app, cover_spy, monkeypatch,
):
    app, _ = toolbox_app
    before = snapshot(app)

    def broken(state, layer_ids):
        raise RuntimeError("injected duplicate failure")

    monkeypatch.setattr(pte, "duplicate_layers", broken)
    app.multiselect(key=PREFIX + "layer_action_layers").set_value([1]).run()
    assert cover_spy["signals"] == []
    button(app, "Duplicate Layers").click().run()
    assert not app.exception

    # The failed action's notice survives its rerun, rendered in the toolbox.
    errors = " ".join(str(item.value) for item in app.error)
    assert "Topology action failed" in errors
    assert "Review the selected topology values" in errors
    assert snapshot(app) == before
    # The cover was painted for the attempt, then cleared: a failed action
    # never requests a replacement rebuild and leaves no marker behind.
    assert cover_spy["signals"] == [False]
    assert cover_spy["replacements"] == 0
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert _markers(app) == []


def test_commit_failure_uncovers_and_reports_the_restored_topology(
    toolbox_app, cover_spy, monkeypatch,
):
    app, _ = toolbox_app
    before = snapshot(app)

    def failing_commit(self):
        if self.active:
            try:
                self._restore_payload(self._snapshot)
            finally:
                self._snapshot = _NO_SNAPSHOT
        if self._on_commit_error is not None:
            self._on_commit_error(RuntimeError("injected commit failure"))
        return False

    monkeypatch.setattr(LazyRollbackTransaction, "commit", failing_commit)
    app.multiselect(key=PREFIX + "layer_action_layers").set_value([1]).run()
    button(app, "Duplicate Layers").click().run()
    assert not app.exception

    errors = " ".join(str(item.value) for item in app.error)
    assert "could not be committed" in errors
    assert "previous topology was restored" in errors
    assert snapshot(app) == before
    # commit() == False is handled explicitly: no covered rebuild for an
    # outcome that restored the previous topology.
    assert cover_spy["signals"] == [False]
    assert cover_spy["replacements"] == 0
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert _markers(app) == []


def test_no_change_batch_clears_the_cover_instead_of_covering_a_rebuild(
    toolbox_app, cover_spy, monkeypatch,
):
    app, _ = toolbox_app
    before = snapshot(app)

    def stale_ids(layer_ids):
        return ["layer-does-not-exist"]

    monkeypatch.setattr(pte, "_unique_ints", stale_ids)
    app.multiselect(key=PREFIX + "layer_action_layers").set_value([1]).run()
    button(app, "Duplicate Layers").click().run()
    assert not app.exception

    warnings = " ".join(str(item.value) for item in app.warning)
    assert "Topology action partly completed" in warnings
    assert "Duplicated 0 layers." in warnings
    assert snapshot(app) == before
    # A batch that changed nothing commits nothing new to rebuild: the
    # cover clears and no replacement is requested.
    assert cover_spy["signals"] == [False]
    assert cover_spy["replacements"] == 0
    assert _markers(app) == []


def test_stale_edge_request_is_rejected_without_painting_a_cover(
    cover_spy, monkeypatch,
):
    state = pte.build_default_state()
    pte.add_layer(state)
    pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    slot = _RecordingSlot()
    cover = transition.WorkspaceActionCover(
        slot, carry_request=lambda: pytest.fail("A rejected request carries nothing"),
    )

    class FakeStreamlit:
        # The production mount prefixes these widget keys.
        session_state = {
            "interface_plotly_topology_edge_sources": ["agent-gone"],
            "interface_plotly_topology_edge_targets": ["agent-gone"],
        }

        @staticmethod
        def columns(count):
            return (FakeStreamlit(), FakeStreamlit())

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        @classmethod
        def multiselect(cls, label, **kwargs):
            source_key, target_key = (
                pte.EDGE_SOURCES_KEY,
                pte.EDGE_TARGETS_KEY,
            )
            key = source_key if label == "Source(s)" else target_key
            return FakeStreamlit.session_state.get(key, [])

        @staticmethod
        def caption(message):
            return None

        @staticmethod
        def subheader(title):
            return None

        @staticmethod
        def button(label, **kwargs):
            return label == "Add Directed Edges"

        @staticmethod
        def rerun():
            return None

    monkeypatch.setattr(pte, "_sanitize_node_key_list", lambda *a, **k: None)
    pte.render_edge_action_controls(
        FakeStreamlit,
        state,
        key_prefix=ttv.PRODUCTION_TOPOLOGY_KEY_PREFIX,
        action_cover=cover,
    )
    notice = FakeStreamlit.session_state[PREFIX + "notice"]
    assert notice["level"] == "warning"
    assert "stale" in notice["message"]
    # Rejected before the first mutation: nothing was painted, and the
    # finish call stays the latch's no-op instead of clearing or carrying.
    assert slot.writes == []
    assert _cover_calls(cover_spy) == {"signals": [], "replacements": 0}


def test_single_node_additions_and_cluster_spawn_split_the_cover(
    toolbox_app, cover_spy,
):
    app, _ = toolbox_app
    agent_count = len(app.session_state[PREFIX + "state"].agent_descriptors)

    button(app, "Add Agent Node").click().run()
    assert not app.exception
    assert len(app.session_state[PREFIX + "state"].agent_descriptors) == (
        agent_count + 1
    )
    # Single-node additions keep their immediate behaviour: no cover.
    assert _cover_calls(cover_spy) == {"signals": [], "replacements": 0}

    button(app, "Add Agent Cluster").click().run()
    assert not app.exception
    cluster_ids = [
        node.id
        for node in pte.all_nodes(app.session_state[PREFIX + "state"])
        if pte.node_kind(node) == pte.NODE_CLUSTER
    ]
    assert cluster_ids
    # The cluster spawn is a Tier 1 action: the marker paints before its
    # snapshot, and the committed rebuild is the one covered replacement.
    assert cover_spy["signals"] == [False, False]
    assert cover_spy["replacements"] == 1
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert _markers(app) == []


def test_preview_add_layer_covers_the_empty_and_non_empty_workspace(
    fresh_preview_app, cover_spy,
):
    app = fresh_preview_app
    assert not app.session_state["layer_"]

    button(app, "Add Layer").click().run()
    assert not app.exception
    assert len(app.session_state["layer_"]) == 1
    # Empty workspace: the cover paints before the first mutation, and the
    # rebuild that mounts the layer is covered through the bootstrap bridge.
    assert cover_spy["signals"] == [False, False]
    assert cover_spy["replacements"] == 1
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert _markers(app) == []

    cover_spy["signals"].clear()
    cover_spy["replacements"] = 0
    button(app, "Add Layer").click().run()
    assert not app.exception
    assert len(app.session_state["layer_"]) == 2
    # Non-empty workspace: the same bridge before the rollback snapshot.
    assert cover_spy["signals"] == [False, False]
    assert cover_spy["replacements"] == 1
    assert _markers(app) == []


def test_first_layer_mount_failure_releases_cover_and_can_retry(
    fresh_preview_app, cover_spy, monkeypatch,
):
    from streamlit_flow.state import StreamlitFlowState
    app = fresh_preview_app
    before = app.session_state["flow_state"]

    def fail_mount(*args, **kwargs):
        raise RuntimeError("injected mount failure")

    with monkeypatch.context() as patch:
        patch.setattr(StreamlitFlowState, "__init__", fail_mount)
        button(app, "Add Layer").click().run()
    assert not app.exception
    assert not app.session_state["layer_"]
    assert app.session_state["flow_state"] is before
    assert "could not be added" in app.error[0].value
    assert _cover_calls(cover_spy) == {"signals": [False], "replacements": 0}
    assert _markers(app) == []
    button(app, "Add Layer").click().run()
    assert not app.exception
    assert len(app.session_state["layer_"]) == 1
    assert not app.error


def test_original_layout_toolbox_keeps_its_immediate_behaviour(
    fresh_preview_app, cover_spy,
):
    app = fresh_preview_app
    app.session_state["_simulation_dashboard_layout_override"] = "Original"
    app.run()
    assert not app.exception

    # The Original layout's toolbox Add Layer runs without any cover.
    button(app, "Add Layer").click().run()
    assert not app.exception
    assert len(app.session_state["layer_"]) == 1
    assert _cover_calls(cover_spy) == {"signals": [], "replacements": 0}
    assert transition.REPLACEMENT_KEY not in app.session_state
