from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs.topology_action_transaction import LazyRollbackTransaction


BASELINE_DIGESTS = {
    "add_agent": "866b5d6144417fad0efd64988b74099f20acd10d7b03d13accd037d567aa9b7d",
    "add_cluster": "21de247d878ef8c7a4eaba7a11ebf7ee78b14938e0e6f805669e67289c011c19",
    "add_cross_edge": "300143c3a34010feec2f01dfb0500b034739db8263cfb835bdb5c7e219481bc8",
    "add_generator": "dee935178a3407e76f8d4287b585235c1a1efe792788123b17575e72fa93d599",
    "add_layer": "11100f569f91645d70d3b761b23738a46a445169af4804e5dc3c10021af82135",
    "add_within_edges": "3ed102db2cfa580784f6073a58af85753ff2e122300f403d8ba5fab6c9234c0a",
    "duplicate_edge": "7512ad7ef1000682e60fe33dff07ae8a98c062000363969e1420b8943593fefb",
    "hide_cluster": "0bd36508d2d60ec1cdf0d7e056a531d2a30ce40d779ca743f815837846842673",
    "remove_agent": "c2b3de41c320a729988f045b61e4fde94f7b84565037c4fa97a06bd8ceb26d42",
    "remove_cluster": "b164529538ee55d81cd420c6510a418b459232506d2d1976f78bb105d11f97d0",
    "remove_edge": "4b7729f0ea994317449ccf1281cc6d7c4584d15a2f7dd0d50047e0f4c9e78471",
    "remove_layer": "a8ab53b92b7b8b7f0ad0a9a45f2b4e13ed5b743ad755c086ef9e8793eccecd7f",
    "swap_layers": "71331146c9cb94a74e6e164bb03e4e4cff40ed182a06a1969738c83b9c0ecce4",
    "visible_layers": "994bb4427d557eab8ff17186700ce1411164bfb94e00af43bde718887aa6fd1c",
}


# Full snapshots after adding the five defaults checked below and retaining
# a valid selected element across layer visibility changes.
CURRENT_DIGESTS = {
    "add_agent": "978d1ae3b20177ca9c98c395d99122447d8305e3a8b8cc361585cf5ec7360928",
    "add_cluster": "645b1749bc336a665e49a3089ecb7b85f76d92381a9cf7e675cc2903d7142d2d",
    "add_cross_edge": "8de271522e1481d0ae2a1f1b96758afb2fe864848350c58a95204e12650de0cc",
    "add_generator": "79193492e7529f45d02bb74759075ffce349ec828cfd7bea79f23a7eca731706",
    "add_layer": "86a387a570b921ec4bec7b46522c6cf76025222f807a81f4d8ed0f5484172fc0",
    "add_within_edges": "44707371d70211518363c49ed26fbf8f732e490d526950be963579221c7f1597",
    "duplicate_edge": "dea530f4a996e8a65c5e46dab603a7ec1dca1268e6de7c107ce48684279642ee",
    "hide_cluster": "432b147a00e83b4308057a2fbedc48adbd3b2e90e5ff8f1adeff1368103c457f",
    "remove_agent": "ad2791b250ec977e33cab892c556affd9a3decd3a7229dd3ad2194bff54b7d21",
    "remove_cluster": "a0151da09226375cd0e007969c45722b071997ec3608cedfe5dc8e6f6273fd6e",
    "remove_edge": "1cb5d4f2e0b1e93d33164a6d61715fcaa01e786380d570a0f8a25c7a82c51c8f",
    "remove_layer": "dd521047c40182bece8b122c411b160f0be383848667d120d36bca13afeedb7d",
    "swap_layers": "517d3138ae3c9237a2b3ceee5d02363c328e5550cc89d01065fbe588b4ba9cbd",
    "visible_layers": "bad597ab6432c969a93beac85bfcf7d214dbc29255d53a86840dee2e0db98ee6"
}


def _seed_state() -> tuple[pte.TopologyEditorState, dict[str, str]]:
    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    pte.add_layer(state)
    agent = pte.add_node(
        state,
        kind=pte.NODE_AGENT,
        layer_id=1,
        label="Seed agent",
    )
    generator = pte.add_node(
        state,
        kind=pte.NODE_GENERATOR,
        layer_id=1,
        label="Seed generator",
    )
    cluster = pte.add_cluster(
        state,
        layer_id=2,
        agent_count=2,
        radius=1.15,
    )
    pte.add_directed_edge(state, agent.id, generator.id)
    child = sorted(
        pte.get_layer(state, 2).cluster_membership[cluster.id]
    )[0]
    pte.add_directed_edge(state, generator.id, child)
    state.agent_descriptors[agent.id]["profile"] = {"seed": True}
    pte.get_layer(state, 1).node_form[agent.id]["profile"] = {
        "seed": True
    }
    state.element_import_context[agent.id] = {"source": "baseline"}
    state.visible_layer_ids = {1, 2}
    state.active_layer_id = 1
    state.selected_element_id = agent.id
    pte.normalize_topology_editor_state(state)
    return state, {
        "agent": agent.id,
        "generator": generator.id,
        "cluster": cluster.id,
        "child": child,
    }


def canonical_toolbox_snapshot(
    state: pte.TopologyEditorState,
) -> dict[str, Any]:
    layers: list[dict[str, Any]] = []
    for layer in sorted(state.layer_, key=lambda item: item.layer_id):
        layers.append(
            {
                "layer_id": layer.layer_id,
                "kind": layer.layer_kind,
                "key": layer.layer_key,
                "label": layer.layer_label,
                "meta": deepcopy(layer.layer_meta),
                "nodes": [
                    {
                        "id": node.id,
                        "kind": pte.node_kind(node),
                        "label": pte.node_label(node),
                        "xy": list(pte.node_xy(node)),
                        "data": deepcopy(node.data),
                        "hidden": bool(node.hidden),
                    }
                    for node in layer.nodes
                ],
                "edges": [
                    {
                        "source": edge.source,
                        "target": edge.target,
                        "kind": pte.edge_kind(edge),
                        "data": deepcopy(edge.data),
                    }
                    for edge in layer.edges
                ],
                "node_form": deepcopy(layer.node_form),
                "cluster_membership": {
                    cluster_id: sorted(child_ids)
                    for cluster_id, child_ids in layer.cluster_membership.items()
                },
                "cluster_form": deepcopy(layer.cluster_form),
                "edge_metadata": deepcopy(layer.edge_metadata),
            }
        )
    return {
        "layers": layers,
        "rendered": {
            "layer_ids": pte.renderable_layer_ids(state),
            "node_ids": sorted(node.id for node in pte.visible_nodes(state)),
            "edges": sorted(
                (
                    str(edge.source),
                    str(edge.target),
                    pte.edge_kind(edge),
                )
                for edge in pte.visible_edges(state)
            ),
        },
        "agents": deepcopy(state.agent_descriptors),
        "generators": deepcopy(state.generator_descriptors),
        "imports": deepcopy(state.element_import_context),
        "active": state.active_layer_id,
        "visible": sorted(state.visible_layer_ids),
        "selected": state.selected_element_id,
        "collapsed": {
            str(layer_id): sorted(cluster_ids)
            for layer_id, cluster_ids in state.collapsed_by_layer.items()
        },
        "next": [
            state.next_layer_id,
            state.next_agent_id,
            state.agent_id_padding_width,
            state.next_generator_id,
            state.next_cluster_id,
        ],
        "revision": state.render_revision,
        "export": pte.to_unified_network_json(deepcopy(state)),
    }


def _snapshot_digest(state: pte.TopologyEditorState) -> str:
    payload = json.dumps(
        canonical_toolbox_snapshot(state),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _staged_add(
    state: pte.TopologyEditorState,
    action: str,
) -> None:
    if action == "add_agent":
        pte.apply_toolbox_add_action(
            state,
            action=pte.NODE_AGENT,
            target_layer_id=2,
        )
    elif action == "add_generator":
        pte.apply_toolbox_add_action(
            state,
            action=pte.NODE_GENERATOR,
            target_layer_id=2,
        )
    else:
        pte.apply_toolbox_add_action(
            state,
            action=pte.NODE_CLUSTER,
            target_layer_id=1,
            agent_count=3,
            radius=1.55,
        )


def _mutations() -> dict[
    str,
    Callable[[pte.TopologyEditorState, dict[str, str]], None],
]:
    return {
        "add_layer": lambda state, _ids: pte.add_layer(state),
        "add_agent": lambda state, _ids: _staged_add(state, "add_agent"),
        "add_generator": lambda state, _ids: _staged_add(
            state, "add_generator"
        ),
        "add_cluster": lambda state, _ids: _staged_add(
            state, "add_cluster"
        ),
        "add_within_edges": lambda state, ids: pte.batch_add_directed_edges(
            state, [ids["generator"]], [ids["agent"]]
        ),
        "add_cross_edge": lambda state, ids: pte.batch_add_directed_edges(
            state, [ids["agent"]], [ids["child"]]
        ),
        "remove_edge": lambda state, ids: pte.batch_remove_directed_edges(
            state, [f"{ids['agent']}->{ids['generator']}"]
        ),
        "remove_agent": lambda state, ids: pte.batch_remove_nodes(
            state, [ids["agent"]]
        ),
        "remove_cluster": lambda state, ids: pte.batch_remove_nodes(
            state, [ids["cluster"]]
        ),
        "remove_layer": lambda state, _ids: pte.batch_remove_layers(
            state, [2]
        ),
        "swap_layers": lambda state, _ids: pte.swap_layer_contents(
            state, 1, 2
        ),
        "visible_layers": lambda state, _ids: pte.set_visible_layers(
            state, {2}
        ),
        "hide_cluster": lambda state, ids: pte.apply_cluster_visibility_across_layers(
            state,
            collapsed_cluster_ids=[ids["cluster"]],
        ),
        "duplicate_edge": lambda state, ids: pte.batch_add_directed_edges(
            state, [ids["agent"]], [ids["generator"]]
        ),
    }


@pytest.mark.parametrize("scenario", sorted(BASELINE_DIGESTS))
def test_toolbox_canonical_outcome_matches_frozen_baseline(
    scenario: str,
) -> None:
    state, ids = _seed_state()
    _mutations()[scenario](state, ids)
    # Keep a full contract for the released editor alongside the original
    # contract for the unchanged parts of the canonical projection.
    assert _snapshot_digest(state) == CURRENT_DIGESTS[scenario]

    def previous_schema(value):
        if isinstance(value, list):
            return [previous_schema(item) for item in value]
        if not isinstance(value, dict):
            return value
        defaults = {
            "allow_sharing": True,
            "decomposition_query_limit": None,
            "pathway_retention_limit": 60,
            "temporary_exit_access": False,
            "max_tool_tasks": 50,
        }
        for key in defaults.keys() & value.keys():
            assert value[key] == defaults[key]
        return {key: previous_schema(item) for key, item in value.items() if key not in defaults}

    projection = previous_schema(canonical_toolbox_snapshot(state))
    if scenario == "visible_layers":
        assert projection["selected"] == ids["agent"]
        assert projection["visible"] == [2]
        # The earlier editor selected the first visible child on this action.
        projection["selected"] = ids["child"]
    payload = json.dumps(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == BASELINE_DIGESTS[scenario]


def test_invalid_toolbox_actions_leave_canonical_state_unchanged() -> None:
    state, ids = _seed_state()
    before = canonical_toolbox_snapshot(state)

    duplicate = pte.batch_add_directed_edges(
        state,
        [ids["agent"]],
        [ids["generator"]],
    )
    assert duplicate["changed"] is False
    assert canonical_toolbox_snapshot(state) == before

    self_edge = pte.batch_add_directed_edges(
        state,
        [ids["agent"]],
        [ids["agent"]],
    )
    assert self_edge["changed"] is False
    assert canonical_toolbox_snapshot(state) == before

    with pytest.raises(pte.TopologyValidationError):
        pte.batch_remove_layers(
            state,
            [layer.layer_id for layer in state.layer_],
        )
    assert canonical_toolbox_snapshot(state) == before


def test_stale_toolbox_widget_values_do_not_damage_topology() -> None:
    state, _ids = _seed_state()
    before = canonical_toolbox_snapshot(state)

    class FakeStreamlit:
        session_state = {
            pte.ADD_LAYER_TARGET_KEY: 999,
            pte.LAYER_ACTION_LAYERS_KEY: [1, 999],
            pte.EDGE_SOURCES_KEY: ["missing"],
            pte.EDGE_TARGETS_KEY: ["missing"],
            pte.REMOVE_ELEMENTS_KEY: ["missing"],
            pte.REMOVE_EDGES_KEY: ["missing->also-missing"],
        }

    pte.sanitize_widget_state(FakeStreamlit, state)

    assert canonical_toolbox_snapshot(state) == before
    assert FakeStreamlit.session_state[pte.LAYER_ACTION_LAYERS_KEY] == [1]
    for key in (
        pte.ADD_LAYER_TARGET_KEY,
        pte.EDGE_SOURCES_KEY,
        pte.EDGE_TARGETS_KEY,
        pte.REMOVE_ELEMENTS_KEY,
        pte.REMOVE_EDGES_KEY,
    ):
        assert key not in FakeStreamlit.session_state


def test_staged_add_target_does_not_change_canonical_active_layer() -> None:
    state, _ids = _seed_state()
    before = canonical_toolbox_snapshot(state)

    class FakeStreamlit:
        session_state = {pte.ADD_LAYER_TARGET_KEY: 2}

    pte.sanitize_widget_state(FakeStreamlit, state)

    assert canonical_toolbox_snapshot(state) == before
    assert FakeStreamlit.session_state[pte.ADD_LAYER_TARGET_KEY] == 2


def test_all_toolbox_selection_buffers_are_canonical_neutral() -> None:
    state, ids = _seed_state()
    before = canonical_toolbox_snapshot(state)
    card_buffers = {
        ids["agent"]: {
            "dirty": True,
            "expanded_section": "profile",
            "unsaved_value": "keep me",
        }
    }

    class FakeStreamlit:
        session_state = {
            pte.ADD_LAYER_TARGET_KEY: 2,
            pte.CLUSTER_AGENT_COUNT_KEY: 8,
            pte.CLUSTER_RADIUS_KEY: 1.55,
            pte.LAYER_ACTION_LAYERS_KEY: [1, 2],
            pte.EDGE_SOURCES_KEY: [ids["agent"]],
            pte.EDGE_TARGETS_KEY: [ids["generator"]],
            pte.REMOVE_ELEMENTS_KEY: [ids["generator"]],
            pte.REMOVE_EDGES_KEY: [
                f"{ids['agent']}->{ids['generator']}"
            ],
            pte.HIDE_CLUSTERS_KEY: [ids["cluster"]],
            "element_settings_card_registry": deepcopy(card_buffers),
        }

    pte.sanitize_widget_state(FakeStreamlit, state)

    assert canonical_toolbox_snapshot(state) == before
    assert FakeStreamlit.session_state[pte.ADD_LAYER_TARGET_KEY] == 2
    assert FakeStreamlit.session_state[pte.CLUSTER_AGENT_COUNT_KEY] == 8
    assert FakeStreamlit.session_state[pte.CLUSTER_RADIUS_KEY] == 1.55
    assert FakeStreamlit.session_state[pte.LAYER_ACTION_LAYERS_KEY] == [1, 2]
    assert FakeStreamlit.session_state[pte.EDGE_SOURCES_KEY] == [ids["agent"]]
    assert FakeStreamlit.session_state[pte.EDGE_TARGETS_KEY] == [
        ids["generator"]
    ]
    assert FakeStreamlit.session_state[pte.REMOVE_ELEMENTS_KEY] == [
        ids["generator"]
    ]
    assert FakeStreamlit.session_state[pte.REMOVE_EDGES_KEY] == [
        f"{ids['agent']}->{ids['generator']}"
    ]
    assert FakeStreamlit.session_state[pte.HIDE_CLUSTERS_KEY] == [
        ids["cluster"]
    ]
    assert (
        FakeStreamlit.session_state["element_settings_card_registry"]
        == card_buffers
    )


def test_imported_agent_data_survives_unrelated_toolbox_action() -> None:
    state, ids = _seed_state()
    imported_descriptor = deepcopy(state.agent_descriptors[ids["agent"]])
    imported_form = deepcopy(
        pte.get_layer(state, 1).node_form[ids["agent"]]
    )
    imported_context = deepcopy(state.element_import_context[ids["agent"]])

    pte.apply_toolbox_add_action(
        state,
        action=pte.NODE_GENERATOR,
        target_layer_id=2,
    )

    assert state.agent_descriptors[ids["agent"]] == imported_descriptor
    assert pte.get_layer(state, 1).node_form[ids["agent"]] == imported_form
    assert state.element_import_context[ids["agent"]] == imported_context
    exported_agents = {
        node["element_id"]: node
        for layer in pte.to_unified_network_json(deepcopy(state))[
            "isolated_layers"
        ]
        for node in layer["network"]["standalone_nodes"]
        if node["element_type"] == pte.NODE_AGENT
    }
    assert exported_agents[ids["agent"]]["profile"] == {"seed": True}


def test_refresh_reuses_only_owned_agent_pathways_and_form_wins():
    state = pte.build_empty_topology_state()
    node = pte.add_node(state, kind=pte.NODE_AGENT)
    supplied = [{"entries": [{"mechanism": "original"}]}]
    pte.save_node_settings(state, node.id, label="Citizen", settings={
        "pathways": supplied, "profile": {"risk": [1]},
    })
    supplied[0]["entries"].clear()
    paths = state.agent_descriptors[node.id]["pathways"]
    assert paths == [{"entries": [{"mechanism": "original"}]}]

    for _ in range(2):
        pte.normalize_topology_editor_state(state)
        descriptor = state.agent_descriptors[node.id]
        form = state.layer_[0].node_form[node.id]
        assert form["pathways"] is descriptor["pathways"] is paths
        assert form["profile"]["risk"] is not descriptor["profile"]["risk"]

    replacement = [{"entries": ["from form"]}]
    form["pathways"] = replacement
    pte.normalize_topology_editor_state(state)
    replacement[0]["entries"].clear()
    assert state.agent_descriptors[node.id]["pathways"] == [{"entries": ["from form"]}]
    assert paths == [{"entries": [{"mechanism": "original"}]}]


@pytest.mark.parametrize("kind", [pte.NODE_GENERATOR, pte.NODE_CLUSTER])
def test_non_agent_pathway_extension_stays_detached(kind):
    state = pte.build_empty_topology_state()
    node = pte.add_node(state, kind=kind)
    supplied = [{"extension": ["original"]}]
    pte.save_node_settings(state, node.id, label=kind, settings={"pathways": supplied})
    pte.normalize_topology_editor_state(state)
    supplied[0]["extension"].clear()
    layer = state.layer_[0]
    form = layer.cluster_form if kind == pte.NODE_CLUSTER else layer.node_form
    assert form[node.id]["pathways"] == [{"extension": ["original"]}]
    if kind == pte.NODE_GENERATOR:
        form[node.id]["pathways"][0]["extension"].clear()
        assert state.generator_descriptors[node.id]["pathways"] == [{"extension": ["original"]}]


def test_hydration_import_and_layer_duplication_detach_nested_pathways():
    state = pte.build_empty_topology_state()
    ids = [pte.add_node(state, kind=pte.NODE_AGENT).id for _ in range(2)]
    raw = asdict(state)
    shared = [{"entries": ["original"]}]
    for node_id in ids:
        raw["agent_descriptors"][node_id]["pathways"] = shared
        raw["layer_"][0]["node_form"][node_id]["pathways"] = shared
    restored = pte.hydrate_topology_editor_state(raw)
    shared[0]["entries"].clear()
    first, second = ids
    assert restored.agent_descriptors[first]["pathways"] == [{"entries": ["original"]}]
    restored.agent_descriptors[first]["pathways"][0]["entries"].append("first")
    assert restored.agent_descriptors[second]["pathways"] == [{"entries": ["original"]}]

    network = pte.to_unified_network_json(restored)
    imported = pte.from_unified_network_json(network)
    for row in network["isolated_layers"][0]["network"]["standalone_nodes"]:
        row["pathways"][0]["entries"].clear()
    original = deepcopy(restored.agent_descriptors[first]["pathways"])
    assert imported.agent_descriptors[first]["pathways"] == original
    duplicated = pte.duplicate_layers(imported, [1])
    copy_id = duplicated["element_id_map"][first]
    imported.agent_descriptors[copy_id]["pathways"][0]["entries"].clear()
    assert imported.agent_descriptors[first]["pathways"] == original


@pytest.mark.parametrize("failure", ["mutation", "commit"])
def test_rollback_restores_pathways_after_nested_mutation(failure):
    state = pte.build_empty_topology_state()
    node = pte.add_node(state, kind=pte.NODE_AGENT)
    pte.save_node_settings(state, node.id, label="Citizen", settings={
        "pathways": [{"entries": ["original"]}],
    })
    pte.normalize_topology_editor_state(state)
    live = {"editor": state}

    def fail_commit():
        raise ValueError("simulated commit failure")

    transaction = LazyRollbackTransaction(
        capture_payload=lambda: live,
        commit_action=fail_commit,
        restore_payload=live.update,
    )
    transaction.begin()
    state.agent_descriptors[node.id]["pathways"][0]["entries"].clear()
    if failure == "commit":
        assert transaction.commit() is False
    else:
        assert transaction.rollback()
    restored = live["editor"]
    expected = [{"entries": ["original"]}]
    assert restored.layer_[0].node_form[node.id]["pathways"] == expected
    assert restored.agent_descriptors[node.id]["pathways"] == expected


def test_cluster_visibility_apply_is_atomic_and_noop_when_unchanged() -> None:
    state, ids = _seed_state()
    layer = pte.get_layer(state, 2)
    child_ids = set(layer.cluster_membership[ids["cluster"]])
    revision_before = state.render_revision

    changed = pte.apply_cluster_visibility_across_layers(
        state,
        collapsed_cluster_ids=[ids["cluster"], "stale-cluster"],
    )

    assert changed is True
    assert state.render_revision == revision_before + 1
    assert state.collapsed_by_layer[2] == {ids["cluster"]}
    rendered_ids = {node.id for node in pte.visible_nodes(state)}
    assert ids["cluster"] in rendered_ids
    assert child_ids.isdisjoint(rendered_ids)
    assert all(
        pte.edge_kind(edge) != pte.EDGE_CLUSTER_MEMBERSHIP
        or edge.source != ids["cluster"]
        for edge in pte.visible_edges(state)
    )

    collapsed_snapshot = canonical_toolbox_snapshot(state)
    assert (
        pte.apply_cluster_visibility_across_layers(
            state,
            collapsed_cluster_ids=[ids["cluster"]],
        )
        is False
    )
    assert canonical_toolbox_snapshot(state) == collapsed_snapshot

    assert (
        pte.apply_cluster_visibility_across_layers(
            state,
            collapsed_cluster_ids=[],
        )
        is True
    )
    assert state.collapsed_by_layer[2] == set()
    assert child_ids.issubset(
        {node.id for node in pte.visible_nodes(state)}
    )


def test_stale_cluster_visibility_buffer_is_sanitized_across_layers() -> None:
    state, ids = _seed_state()
    layer_one_cluster = pte.add_cluster(
        state,
        layer_id=1,
        agent_count=1,
    )
    layer_two_cluster = pte.add_cluster(
        state,
        layer_id=2,
        agent_count=1,
    )
    obsolete_layer_one_key = f"{pte.HIDE_CLUSTERS_KEY}_1"
    obsolete_removed_layer_key = f"{pte.HIDE_CLUSTERS_KEY}_999"

    class FakeStreamlit:
        session_state = {
            pte.HIDE_CLUSTERS_KEY: [
                layer_one_cluster.id,
                ids["cluster"],
                layer_two_cluster.id,
                "missing-cluster",
            ],
            obsolete_layer_one_key: [layer_one_cluster.id],
            obsolete_removed_layer_key: ["missing-cluster"],
        }

    pte.remove_node_cascade(state, ids["cluster"])
    pte.sanitize_widget_state(FakeStreamlit, state)

    assert FakeStreamlit.session_state[pte.HIDE_CLUSTERS_KEY] == [
        layer_one_cluster.id,
        layer_two_cluster.id,
    ]
    assert obsolete_layer_one_key not in FakeStreamlit.session_state
    assert obsolete_removed_layer_key not in FakeStreamlit.session_state
    assert state.collapsed_by_layer[1] == set()
    assert state.collapsed_by_layer[2] == set()


def test_empty_cluster_visibility_buffer_is_preserved_until_apply() -> None:
    state, ids = _seed_state()
    pte.apply_cluster_visibility_across_layers(state, [ids["cluster"]])
    selection_key = pte.HIDE_CLUSTERS_KEY

    class FakeStreamlit:
        session_state = {selection_key: []}

    before = canonical_toolbox_snapshot(state)
    pte.sanitize_widget_state(FakeStreamlit, state)

    assert FakeStreamlit.session_state[selection_key] == []
    assert canonical_toolbox_snapshot(state) == before


def test_layer_action_selection_is_sanitized_without_commit_or_rerun() -> None:
    state, _ids = _seed_state()
    key_prefix = "micro_fragment_test"
    selection_key = f"{key_prefix}_layer_action_layers"
    callback_count = 0

    class Column:
        def __enter__(self) -> Column:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class FakeStreamlit:
        session_state: dict[str, Any] = {selection_key: [1, 999]}
        button_states: dict[str, bool] = {}
        rerun_count = 0

        @classmethod
        def multiselect(cls, _label: str, **kwargs: Any) -> list[int]:
            return list(cls.session_state.get(kwargs["key"], []))

        @staticmethod
        def columns(count: int) -> list[Column]:
            return [Column() for _ in range(count)]

        @classmethod
        def button(cls, label: str, **kwargs: Any) -> bool:
            cls.button_states[label] = bool(kwargs.get("disabled", False))
            return False

        @staticmethod
        def caption(_message: str) -> None:
            return None

        @classmethod
        def rerun(cls) -> None:
            cls.rerun_count += 1

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    before = canonical_toolbox_snapshot(state)
    pte.render_layer_action_controls(
        FakeStreamlit,
        state,
        key_prefix=key_prefix,
        before_rerun=commit,
    )

    assert FakeStreamlit.session_state[selection_key] == [1]
    assert FakeStreamlit.button_states == {
        "Duplicate Layers": False,
        "Swap Contents": True,
        "Remove Layers": False,
    }
    assert callback_count == 0
    assert FakeStreamlit.rerun_count == 0
    assert canonical_toolbox_snapshot(state) == before


class _MicroFragmentColumn:
    def __enter__(self) -> _MicroFragmentColumn:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class _MicroFragmentStreamlit:
    session_state: dict[str, Any] = {}
    button_states: dict[str, bool] = {}
    pressed_buttons: set[str] = set()
    captions: list[str] = []
    rerun_count = 0

    @classmethod
    def reset(
        cls,
        session_state: dict[str, Any],
        *,
        pressed_buttons: set[str] | None = None,
    ) -> None:
        cls.session_state = deepcopy(session_state)
        cls.button_states = {}
        cls.pressed_buttons = set(pressed_buttons or set())
        cls.captions = []
        cls.rerun_count = 0

    @classmethod
    def multiselect(cls, _label: str, **kwargs: Any) -> list[Any]:
        key = str(kwargs["key"])
        if key not in cls.session_state and "default" in kwargs:
            cls.session_state[key] = list(kwargs["default"])
        return list(cls.session_state.get(key, []))

    @classmethod
    def button(cls, label: str, **kwargs: Any) -> bool:
        disabled = bool(kwargs.get("disabled", False))
        cls.button_states[label] = disabled
        return label in cls.pressed_buttons and not disabled

    @staticmethod
    def columns(count: int) -> list[_MicroFragmentColumn]:
        return [_MicroFragmentColumn() for _ in range(count)]

    @classmethod
    def caption(cls, message: str) -> None:
        cls.captions.append(str(message))

    @staticmethod
    def subheader(_message: str) -> None:
        return None

    @staticmethod
    def divider() -> None:
        return None

    @classmethod
    def rerun(cls) -> None:
        cls.rerun_count += 1


def test_visibility_microfragment_stages_without_mutating_canonical_state() -> None:
    state, _ids = _seed_state()
    key_prefix = "visibility_micro_fragment"
    selection_key = f"{key_prefix}_visible_layers_widget"
    callback_count = 0
    _MicroFragmentStreamlit.reset({selection_key: [2, 3, 999]})

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    before = canonical_toolbox_snapshot(state)
    pte.render_layer_visibility_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=key_prefix,
        before_rerun=commit,
    )

    assert canonical_toolbox_snapshot(state) == before
    assert _MicroFragmentStreamlit.session_state[selection_key] == [2, 3]
    assert _MicroFragmentStreamlit.button_states["Apply Visible Layers"] is False
    assert callback_count == 0
    assert _MicroFragmentStreamlit.rerun_count == 0


def test_visibility_microfragment_applies_once_from_fresh_selection() -> None:
    state, _ids = _seed_state()
    key_prefix = "visibility_apply_fragment"
    selection_key = f"{key_prefix}_visible_layers_widget"
    callback_count = 0
    _MicroFragmentStreamlit.reset(
        {selection_key: [2, 3]},
        pressed_buttons={"Apply Visible Layers"},
    )

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    pte.render_layer_visibility_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=key_prefix,
        before_rerun=commit,
    )

    assert state.visible_layer_ids == {2, 3}
    assert callback_count == 1
    assert _MicroFragmentStreamlit.rerun_count == 1


def test_edge_and_removal_microfragments_are_canonical_neutral() -> None:
    state, ids = _seed_state()
    edge_prefix = "edge_micro_fragment"
    removal_prefix = "removal_micro_fragment"
    edge_source_key = f"{edge_prefix}_edge_sources"
    edge_target_key = f"{edge_prefix}_edge_targets"
    remove_elements_key = f"{removal_prefix}_remove_elements"
    remove_edges_key = f"{removal_prefix}_remove_edges"
    callback_count = 0
    before = canonical_toolbox_snapshot(state)

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    _MicroFragmentStreamlit.reset(
        {
            edge_source_key: [ids["agent"], "stale-agent"],
            edge_target_key: [ids["child"]],
        }
    )
    pte.render_edge_action_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=edge_prefix,
        before_rerun=commit,
    )
    assert _MicroFragmentStreamlit.session_state[edge_source_key] == [
        ids["agent"]
    ]
    assert _MicroFragmentStreamlit.button_states["Add Directed Edges"] is False
    assert any("1 new edges" in value for value in _MicroFragmentStreamlit.captions)

    _MicroFragmentStreamlit.reset(
        {
            remove_elements_key: [ids["generator"], "stale-agent"],
            remove_edges_key: [
                f"{ids['agent']}->{ids['generator']}",
                "stale->edge",
            ],
        }
    )
    pte.render_removal_action_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=removal_prefix,
        before_rerun=commit,
    )
    assert _MicroFragmentStreamlit.session_state[remove_elements_key] == [
        ids["generator"]
    ]
    assert _MicroFragmentStreamlit.session_state[remove_edges_key] == [
        f"{ids['agent']}->{ids['generator']}"
    ]
    assert _MicroFragmentStreamlit.button_states[
        "Remove Selected Elements"
    ] is False
    assert _MicroFragmentStreamlit.button_states[
        "Remove Selected Edges"
    ] is False
    assert canonical_toolbox_snapshot(state) == before
    assert callback_count == 0
    assert _MicroFragmentStreamlit.rerun_count == 0


def test_microfragments_reject_stale_selection_without_mutation_or_commit() -> None:
    state, _ids = _seed_state()
    before = canonical_toolbox_snapshot(state)
    callback_count = 0

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    visibility_prefix = "stale_visibility_micro_fragment"
    _MicroFragmentStreamlit.reset(
        {f"{visibility_prefix}_visible_layers_widget": [999]},
        pressed_buttons={"Apply Visible Layers"},
    )
    pte.render_layer_visibility_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=visibility_prefix,
        before_rerun=commit,
    )
    assert _MicroFragmentStreamlit.button_states["Apply Visible Layers"] is True

    edge_prefix = "stale_edge_micro_fragment"
    _MicroFragmentStreamlit.reset(
        {
            f"{edge_prefix}_edge_sources": ["stale-source"],
            f"{edge_prefix}_edge_targets": ["stale-target"],
        },
        pressed_buttons={"Add Directed Edges"},
    )
    pte.render_edge_action_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=edge_prefix,
        before_rerun=commit,
    )
    assert _MicroFragmentStreamlit.button_states["Add Directed Edges"] is True

    removal_prefix = "stale_removal_micro_fragment"
    _MicroFragmentStreamlit.reset(
        {
            f"{removal_prefix}_remove_elements": ["stale-element"],
            f"{removal_prefix}_remove_edges": ["stale-source->stale-target"],
        },
        pressed_buttons={
            "Remove Selected Elements",
            "Remove Selected Edges",
        },
    )
    pte.render_removal_action_controls(
        _MicroFragmentStreamlit,
        state,
        key_prefix=removal_prefix,
        before_rerun=commit,
    )
    assert _MicroFragmentStreamlit.button_states[
        "Remove Selected Elements"
    ] is True
    assert _MicroFragmentStreamlit.button_states[
        "Remove Selected Edges"
    ] is True

    assert canonical_toolbox_snapshot(state) == before
    assert callback_count == 0
    assert _MicroFragmentStreamlit.rerun_count == 0


def test_embedded_view_change_crosses_commit_barrier_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, _ids = _seed_state()
    callback_count = 0

    class FakeStreamlit:
        session_state: dict[str, Any] = {}
        rerun_count = 0

        @classmethod
        def rerun(cls) -> None:
            cls.rerun_count += 1

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    def change_view(
        _st: Any,
        candidate: pte.TopologyEditorState,
        **_kwargs: Any,
    ) -> None:
        pte.set_visible_layers(candidate, {2})

    monkeypatch.setattr(pte, "_render_toolbox", change_view)
    pte.render_topology_toolbox(
        FakeStreamlit,
        state,
        before_rerun=commit,
        full_rerun_on_view_change=True,
    )

    assert callback_count == 1
    assert FakeStreamlit.rerun_count == 1
    assert state.visible_layer_ids == {2}


def test_unchanged_view_does_not_cross_commit_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, _ids = _seed_state()
    callback_count = 0

    class FakeStreamlit:
        session_state: dict[str, Any] = {}
        rerun_count = 0

        @classmethod
        def rerun(cls) -> None:
            cls.rerun_count += 1

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    monkeypatch.setattr(
        pte,
        "_render_toolbox",
        lambda _st, _state, **_kwargs: None,
    )
    pte.render_topology_toolbox(
        FakeStreamlit,
        state,
        before_rerun=commit,
        full_rerun_on_view_change=True,
    )

    assert callback_count == 0
    assert FakeStreamlit.rerun_count == 0


def test_cluster_visibility_does_not_cross_structural_commit_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, ids = _seed_state()
    callback_count = 0

    class FakeStreamlit:
        session_state: dict[str, Any] = {}
        rerun_count = 0

        @classmethod
        def rerun(cls) -> None:
            cls.rerun_count += 1

    def commit() -> None:
        nonlocal callback_count
        callback_count += 1

    def apply_visibility(
        _st: Any,
        candidate: pte.TopologyEditorState,
        **_kwargs: Any,
    ) -> None:
        pte.apply_cluster_visibility_across_layers(
            candidate,
            collapsed_cluster_ids=[ids["cluster"]],
        )

    monkeypatch.setattr(pte, "_render_toolbox", apply_visibility)
    pte.render_topology_toolbox(
        FakeStreamlit,
        state,
        before_rerun=commit,
        full_rerun_on_view_change=True,
    )

    assert callback_count == 0
    assert FakeStreamlit.rerun_count == 0  # real Cluster Apply owns its rerun
    assert state.collapsed_by_layer[2] == {ids["cluster"]}


def test_interface_uses_fragment_and_form_execution_boundaries() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "simulation_engine"
        / "interface_designs"
        / "interface_v0.0004_1.py"
    ).read_text(encoding="utf-8")
    toolbox_source = Path(pte.__file__).read_text(encoding="utf-8")

    assert "@st.fragment\ndef _render_embedded_plotly_toolbox" in source
    assert (
        "@st.fragment\ndef _render_embedded_plotly_layer_actions" in source
    )
    assert (
        "@st.fragment\ndef _render_embedded_plotly_visibility_actions"
        in source
    )
    assert (
        "@st.fragment\ndef _render_embedded_plotly_edge_actions" in source
    )
    assert (
        "@st.fragment\ndef _render_embedded_plotly_removal_actions" in source
    )
    assert "@st.fragment\ndef _render_topology_visualization_fragment" in source
    assert (
        "visibility_renderer=_mount_embedded_plotly_visibility_actions"
        in source
    )
    assert "edge_action_renderer=_mount_embedded_plotly_edge_actions" in source
    assert (
        "removal_action_renderer=_mount_embedded_plotly_removal_actions"
        in source
    )
    assert "layer_action_renderer=_mount_embedded_plotly_layer_actions" in source
    assert "def render_layer_visibility_controls(" in toolbox_source
    assert "def render_edge_action_controls(" in toolbox_source
    assert "def render_removal_action_controls(" in toolbox_source
    assert "def render_layer_action_controls(" in toolbox_source
    assert '"Apply Visible Layers"' in toolbox_source
    assert "full_rerun_on_view_change=True" in source
    assert """{_widget_key('state')}_add_element_form""" in toolbox_source
    assert '"Add to layer"' in toolbox_source
    hide_cluster_source = toolbox_source.split(
        "    if cluster_ids:\n", 1
    )[1].split("\ndef _directed_target_options", 1)[0]
    assert "_widget_key('hide_clusters')" in hide_cluster_source
    assert "with st.form(" in hide_cluster_source
    assert 'st.form_submit_button(\n                "Apply"' in hide_cluster_source
    assert "if apply_clicked:" in hide_cluster_source
    assert "update_cluster_visibility_view(" in hide_cluster_source
    assert "@st.cache_data" not in toolbox_source
    assert "@st.cache_resource" not in toolbox_source
