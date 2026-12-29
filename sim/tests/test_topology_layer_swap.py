"""Swap Contents moves cross-layer definition contents with the layers.

A cross-layer definition is the identity of one layer pair (key, synthetic
layer id, label). Swapping two layers' contents relabels every pair that
touches them, so each definition's contents -- its participant positions and
the cross-layer edges tagged with it -- move to the definition of the pair
they now span, created if missing. Identities stay with their layer pair,
like the layer containers, and like the interface, which keys committed
cross layers by pair and keeps them while both source layers exist.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import random

import pytest
import streamlit as st

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.fragment_app_test import FragmentAppTest


INTERFACE = Path(__file__).resolve().parents[1] / "simulation_engine/interface_designs/interface_v0.0004_1.py"
PREFIX = "interface_plotly_topology_"


def _tagged_state() -> pte.TopologyEditorState:
    """Seeded three-layer topology whose cross-layer edges carry definition tags."""
    state = pte._build_seeded_topology_state()
    pte._materialize_cross_layer_definitions(state)
    return state


def _layer_key_of(state, node_id: str) -> str:
    node = pte.get_node(state, node_id)
    return pte._ensure_layer_key(pte.get_layer(state, pte.node_layer_id(node)))


def _pair(definition) -> frozenset[str]:
    return frozenset((definition.bottom_layer_key, definition.top_layer_key))


def _definitions_by_pair(state) -> dict[frozenset[str], pte.CrossLayerDefinition]:
    return {_pair(definition): definition for definition in state.cross_layer_definitions}


def _tagged_edges_by_pair(state) -> dict[frozenset[str], set[tuple[str, str]]]:
    by_key = {definition.layer_key: definition for definition in state.cross_layer_definitions}
    grouped: dict[frozenset[str], set[tuple[str, str]]] = {}
    for edge in pte.all_edges(state):
        tag = str((edge.data or {}).get("synthetic_layer_key", "") or "")
        if pte.edge_kind(edge) == pte.EDGE_CROSS_LAYER and tag:
            grouped.setdefault(_pair(by_key[tag]), set()).add((edge.source, edge.target))
    return grouped


def _definition_snapshot(state):
    return sorted(
        (
            definition.layer_id,
            definition.layer_key,
            definition.layer_label,
            definition.bottom_layer_key,
            definition.top_layer_key,
            tuple(sorted(definition.participant_positions.items())),
            tuple(sorted(definition.layer_meta.items())),
        )
        for definition in state.cross_layer_definitions
    )


def _assert_cross_layer_consistency(state) -> None:
    """Every tag names the pair its edge spans; every export group stays on its pair."""
    pte.validate_topology_identity_integrity(state)
    by_key = {definition.layer_key: definition for definition in state.cross_layer_definitions}
    for edge in pte.all_edges(state):
        tag = str((edge.data or {}).get("synthetic_layer_key", "") or "")
        if pte.edge_kind(edge) != pte.EDGE_CROSS_LAYER or not tag:
            continue
        endpoint_pair = frozenset((_layer_key_of(state, edge.source), _layer_key_of(state, edge.target)))
        assert endpoint_pair == _pair(by_key[tag]), (edge.id, tag)
    for definition in state.cross_layer_definitions:
        for participant_id in definition.participant_positions:
            assert _layer_key_of(state, participant_id) in _pair(definition), (definition.layer_key, participant_id)
    pairs = [_pair(definition) for definition in state.cross_layer_definitions]
    assert len(pairs) == len(set(pairs)), "one definition per layer pair"
    for network in pte.to_unified_network_json(deepcopy(state))["cross_layers"]:
        body = network["cross_layer_network"]
        layers = {body["bottom_layer_key"], body["top_layer_key"]}
        assert {participant["origin_layer_key"] for participant in body["participants"]} <= layers
        for edge in body["edges"]:
            assert _layer_key_of(state, edge["source_element_id"]) in layers
            assert _layer_key_of(state, edge["target_element_id"]) in layers


# ---------------------------------------------------------------------------
# Direct API
# ---------------------------------------------------------------------------


def test_tagged_swap_commits_and_moves_contents_to_the_new_pairs():
    state = _tagged_state()
    before_participants = {
        pair: dict(definition.participant_positions)
        for pair, definition in _definitions_by_pair(state).items()
    }
    before_edges = _tagged_edges_by_pair(state)
    before_identities = {
        pair: (definition.layer_key, definition.layer_id, definition.layer_label)
        for pair, definition in _definitions_by_pair(state).items()
    }
    pair_12 = frozenset(("layer_1", "layer_2"))
    pair_23 = frozenset(("layer_2", "layer_3"))

    pte.swap_layer_contents(state, 1, 3)

    _assert_cross_layer_consistency(state)
    after = _definitions_by_pair(state)
    # Identities stay with their pair; contents trade places with the swap.
    assert {
        pair: (definition.layer_key, definition.layer_id, definition.layer_label)
        for pair, definition in after.items()
    } == before_identities
    assert after[pair_23].participant_positions == before_participants[pair_12]
    assert after[pair_12].participant_positions == before_participants[pair_23]
    assert _tagged_edges_by_pair(state) == {
        pair_23: before_edges[pair_12],
        pair_12: before_edges[pair_23],
    }


def test_swap_into_a_new_pair_creates_one_definition_for_the_moved_contents():
    state = _tagged_state()
    before = _definitions_by_pair(state)
    pair_12 = frozenset(("layer_1", "layer_2"))
    pair_13 = frozenset(("layer_1", "layer_3"))
    pair_23 = frozenset(("layer_2", "layer_3"))
    moved_participants = dict(before[pair_23].participant_positions)
    moved_edges = _tagged_edges_by_pair(state)[pair_23]
    unchanged_12 = deepcopy(before[pair_12])
    kept_23_identity = (before[pair_23].layer_id, before[pair_23].layer_key)

    pte.swap_layer_contents(state, 1, 2)

    _assert_cross_layer_consistency(state)
    after = _definitions_by_pair(state)
    assert set(after) == {pair_12, pair_13, pair_23}
    # {1,2} maps onto itself, so its definition keeps everything.
    assert after[pair_12] == unchanged_12
    assert after[pair_13].participant_positions == moved_participants
    assert _tagged_edges_by_pair(state)[pair_13] == moved_edges
    # {2,3} keeps its identity with nothing mapped onto it, like a pair whose
    # cross edges were all removed.
    assert (after[pair_23].layer_id, after[pair_23].layer_key) == kept_23_identity
    assert after[pair_23].participant_positions == {}
    assert pair_23 not in _tagged_edges_by_pair(state)
    new_ids = {definition.layer_id for definition in after.values()}
    layer_ids = {layer.layer_id for layer in state.layer_}
    assert len(new_ids) == 3 and not (new_ids & layer_ids)


def test_swap_onto_existing_pairs_twice_is_exact():
    state = _tagged_state()
    original = deepcopy(state)

    pte.swap_layer_contents(state, 1, 3)
    pte.swap_layer_contents(state, 1, 3)

    _assert_cross_layer_consistency(state)
    assert _definition_snapshot(state) == _definition_snapshot(original)
    assert pte.to_unified_network_json(deepcopy(state)) == pte.to_unified_network_json(deepcopy(original))


@pytest.mark.parametrize("layers", [(1, 3), (1, 2), (2, 3)])
def test_swapping_twice_restores_every_definition_content(layers):
    state = _tagged_state()
    original = deepcopy(state)
    original_contents = {
        pair: dict(definition.participant_positions)
        for pair, definition in _definitions_by_pair(original).items()
    }
    original_identities = {
        pair: (definition.layer_id, definition.layer_key)
        for pair, definition in _definitions_by_pair(original).items()
    }

    pte.swap_layer_contents(state, *layers)
    pte.swap_layer_contents(state, *layers)

    _assert_cross_layer_consistency(state)
    restored = _definitions_by_pair(state)
    for pair, participants in original_contents.items():
        assert restored[pair].participant_positions == participants
        assert (restored[pair].layer_id, restored[pair].layer_key) == original_identities[pair]
    for pair in set(restored) - set(original_contents):
        assert restored[pair].participant_positions == {}, "only empty leftovers may remain"
    assert _tagged_edges_by_pair(state) == _tagged_edges_by_pair(original)
    assert {layer.layer_id: sorted(n.id for n in layer.nodes) for layer in state.layer_} == {
        layer.layer_id: sorted(n.id for n in layer.nodes) for layer in original.layer_
    }


def test_untagged_network_swap_is_unchanged():
    state = pte._build_seeded_topology_state()
    assert state.cross_layer_definitions == []

    pte.swap_layer_contents(state, 1, 3)

    assert state.cross_layer_definitions == []
    assert not any(
        (edge.data or {}).get("synthetic_layer_key")
        for edge in pte.all_edges(state)
    )
    _assert_cross_layer_consistency(state)


def test_duplicate_then_swap_first_and_last_layer_commits():
    state = pte._build_seeded_topology_state()
    pte.duplicate_layers(state, [1])
    layer_ids = sorted(layer.layer_id for layer in state.layer_)

    pte.swap_layer_contents(state, layer_ids[0], layer_ids[-1])

    _assert_cross_layer_consistency(state)


def test_random_edit_sequences_keep_cross_layer_definitions_consistent():
    for seed in range(150):
        rng = random.Random(seed)
        state = _tagged_state() if seed % 2 else pte._build_seeded_topology_state()
        for step in range(10):
            layer_ids = sorted(layer.layer_id for layer in state.layer_)
            operation = rng.choice(["swap", "swap", "duplicate", "add_edge", "remove_edge"])
            try:
                if operation == "swap":
                    a, b = rng.sample(layer_ids, 2)
                    pte.swap_layer_contents(state, a, b)
                elif operation == "duplicate" and len(layer_ids) < 6:
                    pte.duplicate_layers(state, [rng.choice(layer_ids)])
                elif operation == "add_edge":
                    pte.set_full_view(state)
                    nodes = pte.all_nodes(state)
                    source, target = rng.sample(nodes, 2)
                    if pte.node_layer_id(source) != pte.node_layer_id(target):
                        pte.add_directed_edge(state, source.id, target.id)
                elif operation == "remove_edge":
                    keys = pte.directed_edge_option_keys(state, visible_only=False)
                    if keys:
                        pte.batch_remove_directed_edges(state, [rng.choice(keys)])
            except pte.TopologyValidationError:
                continue
            try:
                _assert_cross_layer_consistency(state)
            except (AssertionError, pte.TopologyValidationError) as exc:
                raise AssertionError(f"seed {seed} step {step} after {operation}: {exc}") from exc


# ---------------------------------------------------------------------------
# Production Preview
# ---------------------------------------------------------------------------


@pytest.fixture
def preview_app(tmp_path, monkeypatch):
    monkeypatch.setenv("PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("SIMULATION_ARTIFACT_RUNTIME_ROOT", str(tmp_path / "artifacts"))

    @st.fragment
    def inline_element_window(*, context, render_content, on_close):
        render_content(st.container(), st.container())

    monkeypatch.setattr(pew, "element_window", inline_element_window)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=60).run()
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    return app


def _click(app, label):
    next(item for item in app.button if item.label == label).click().run()
    assert not app.exception, (label, app.exception)


def _assert_action_committed(app, step):
    notices = [str(item.value) for item in [*app.error, *app.warning]]
    assert not any("could not be committed" in notice or "failed" in notice.lower() for notice in notices), (step, notices)


def _three_layers_with_cross_edges(app):
    for _ in range(3):
        _click(app, "Add Layer")
    for layer_id in sorted(layer.layer_id for layer in app.session_state[PREFIX + "state"].layer_):
        app.selectbox(key=PREFIX + "add_layer_target").set_value(layer_id).run()
        _click(app, "Add Agent Node")
    state = app.session_state[PREFIX + "state"]
    by_layer: dict[int, list[str]] = {}
    for node in pte.all_nodes(state):
        by_layer.setdefault(pte.node_layer_id(node), []).append(node.id)
    first, second, third = sorted(by_layer)
    for lower, upper in ((first, second), (second, third)):
        app.multiselect(key=PREFIX + "edge_sources").set_value([by_layer[lower][0]]).run()
        app.multiselect(key=PREFIX + "edge_targets").set_value([by_layer[upper][0]]).run()
        _click(app, "Add Directed Edges")
    return first, second, third


def _assert_interface_matches_editor(app, step):
    """The committed synthetic cross layers are exactly the editor's definitions."""
    state = app.session_state[PREFIX + "state"]
    editor_pairs = {
        (definition.layer_id, _pair(definition)) for definition in state.cross_layer_definitions
    }
    interface_pairs = {
        (int(layer.layer_id), frozenset((layer.layer_meta.get("bottom_layer_key"), layer.layer_meta.get("top_layer_key"))))
        for layer in app.session_state["layer_"]
        if layer.layer_meta.get("bottom_layer_key") and layer.layer_meta.get("top_layer_key")
    }
    assert editor_pairs == interface_pairs, step
    _assert_cross_layer_consistency(state)


def test_preview_swap_into_a_new_pair_and_back_commits(preview_app):
    app = preview_app
    first, second, _third = _three_layers_with_cross_edges(app)
    _assert_interface_matches_editor(app, "edges added")
    before = {
        pair: dict(definition.participant_positions)
        for pair, definition in _definitions_by_pair(app.session_state[PREFIX + "state"]).items()
    }

    for step in ("swap", "swap back"):
        app.multiselect(key=PREFIX + "layer_action_layers").set_value([first, second]).run()
        _click(app, "Swap Contents")
        _assert_action_committed(app, step)
        app.run()
        _assert_interface_matches_editor(app, step)

    restored = _definitions_by_pair(app.session_state[PREFIX + "state"])
    for pair, participants in before.items():
        assert restored[pair].participant_positions == participants


def test_preview_duplicate_then_swap_commits(preview_app):
    app = preview_app
    first, _second, _third = _three_layers_with_cross_edges(app)
    app.multiselect(key=PREFIX + "layer_action_layers").set_value([first]).run()
    _click(app, "Duplicate Layers")
    state = app.session_state[PREFIX + "state"]
    layer_ids = sorted(layer.layer_id for layer in state.layer_)
    moved = sorted(node.id for node in pte.get_layer(state, layer_ids[0]).nodes)

    app.multiselect(key=PREFIX + "layer_action_layers").set_value([layer_ids[0], layer_ids[-1]]).run()
    _click(app, "Swap Contents")

    _assert_action_committed(app, "swap after duplicate")
    state = app.session_state[PREFIX + "state"]
    assert sorted(node.id for node in pte.get_layer(state, layer_ids[-1]).nodes) == moved
    _assert_interface_matches_editor(app, "swap after duplicate")
