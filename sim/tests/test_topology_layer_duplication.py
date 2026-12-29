from __future__ import annotations

from copy import deepcopy
import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte


def _seed_connected_topology() -> tuple[pte.TopologyEditorState, dict[str, str]]:
    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    pte.add_layer(state)
    first_agent = pte.add_node(
        state,
        kind=pte.NODE_AGENT,
        layer_id=1,
        label="Control agent",
        x=-1.25,
        y=2.5,
    )
    generator = pte.add_node(
        state,
        kind=pte.NODE_GENERATOR,
        layer_id=1,
        label="Control generator",
        x=1.5,
        y=-0.25,
    )
    cluster = pte.add_cluster(
        state,
        layer_id=2,
        agent_count=1,
        radius=1.75,
    )
    child = pte.child_agents_for_cluster(state, cluster.id)[0]
    external_agent = pte.add_node(
        state,
        kind=pte.NODE_AGENT,
        layer_id=3,
        label="Unselected agent",
    )

    pte.add_directed_edge(state, first_agent.id, generator.id)
    pte.add_directed_edge(state, generator.id, child.id)
    pte.add_directed_edge(state, child.id, external_agent.id)
    pte._materialize_cross_layer_definitions(state)

    layer_one = pte.get_layer(state, 1)
    layer_two = pte.get_layer(state, 2)
    layer_one.layer_kind = "imported-treatment-candidate"
    layer_one.layer_meta = {
        "owner": first_agent.id,
        "source_layer": layer_one.layer_key,
    }
    layer_two.layer_meta = {"cluster_ref": cluster.id}

    within_edge = next(
        edge
        for edge in layer_one.edges
        if edge.source == first_agent.id and edge.target == generator.id
    )
    internal_cross_edge = next(
        edge
        for edge in layer_one.edges
        if edge.source == generator.id and edge.target == child.id
    )
    layer_one.edge_metadata[f"{first_agent.id}->{generator.id}"] = {
        "edge": within_edge.id,
        "prompt": f"Route {first_agent.id} to {generator.id}",
    }
    layer_one.edge_metadata[f"{generator.id}->{child.id}"] = {
        "edge": internal_cross_edge.id,
        "narrative": f"Bridge {generator.id} to {child.id}",
    }

    authored_agent_settings = {
        **state.agent_descriptors[first_agent.id],
        "id": first_agent.id,
        "profile": {
            first_agent.id: {
                "pathway": [
                    generator.id,
                    f"Use {first_agent.id}, not {first_agent.id}0",
                    "Agent 1",
                ]
            }
        },
        "agent_prompt_design": {
            "system": f"Coordinate {first_agent.id} with {generator.id}.",
            "contract": {"edge_id": within_edge.id},
        },
    }
    state.agent_descriptors[first_agent.id] = authored_agent_settings
    layer_one.node_form[first_agent.id] = deepcopy(authored_agent_settings)

    authored_generator_settings = {
        **state.generator_descriptors[generator.id],
        "id": generator.id,
        "generator_contract": {
            "actor": generator.id,
            "target": child.id,
            "network": internal_cross_edge.id,
        },
        "builder_draft": {
            "source": layer_one.layer_key,
            "text": f"{generator.id} -> {child.id}",
        },
    }
    state.generator_descriptors[generator.id] = authored_generator_settings
    layer_one.node_form[generator.id] = deepcopy(authored_generator_settings)
    state.element_import_context[first_agent.id] = {
        "element": first_agent.id,
        "layer": layer_one.layer_key,
        "metadata": {generator.id: internal_cross_edge.id},
    }

    internal_definition = next(
        definition
        for definition in state.cross_layer_definitions
        if {
            definition.bottom_layer_key,
            definition.top_layer_key,
        }
        == {layer_one.layer_key, layer_two.layer_key}
    )
    internal_definition.layer_label = (
        f"Network {generator.id} to {child.id}"
    )
    internal_definition.layer_meta["authored_edge"] = internal_cross_edge.id
    internal_definition.participant_positions = {
        generator.id: pte.node_xy(generator),
        child.id: pte.node_xy(child),
    }

    state.visible_layer_ids = {1, 2, 3}
    state.active_layer_id = 1
    state.selected_element_id = first_agent.id
    pte.normalize_topology_editor_state(state)
    pte.validate_topology_identity_integrity(state)
    return state, {
        "agent": first_agent.id,
        "generator": generator.id,
        "cluster": cluster.id,
        "child": child.id,
        "external": external_agent.id,
        "within_edge": within_edge.id,
        "internal_cross_edge": internal_cross_edge.id,
    }


def test_duplicate_connected_layers_isomorphic_remapped_and_detached() -> None:
    state, ids = _seed_connected_topology()
    original_max_layer_id = max(
        [layer.layer_id for layer in state.layer_]
        + [definition.layer_id for definition in state.cross_layer_definitions]
    )
    original_layer_one = deepcopy(pte.get_layer(state, 1))
    original_layer_two = deepcopy(pte.get_layer(state, 2))
    original_agent_descriptor = deepcopy(
        state.agent_descriptors[ids["agent"]]
    )
    original_generator_descriptor = deepcopy(
        state.generator_descriptors[ids["generator"]]
    )
    original_cross_count = len(state.cross_layer_definitions)

    result = pte.duplicate_layers(state, [1, 2])

    assert result["changed"] is True
    assert result["duplicated_layer_count"] == 2
    assert result["duplicated_cross_layer_count"] == 1
    assert result["duplicated_element_count"] == 4
    assert result["duplicated_relationship_count"] == 3
    assert min(result["layer_id_map"].values()) > original_max_layer_id
    assert min(result["synthetic_layer_id_map"].values()) > original_max_layer_id
    assert len(state.cross_layer_definitions) == original_cross_count + 1
    pte.validate_topology_identity_integrity(state)

    for old_layer_id, new_layer_id in result["layer_id_map"].items():
        old_layer = pte.get_layer(state, old_layer_id)
        new_layer = pte.get_layer(state, new_layer_id)
        assert old_layer.layer_kind == new_layer.layer_kind
        assert old_layer.layer_label == new_layer.layer_label
        assert len(old_layer.nodes) == len(new_layer.nodes)
        for old_node in old_layer.nodes:
            new_node = pte.get_node(state, result["element_id_map"][old_node.id])
            assert pte.node_kind(new_node) == pte.node_kind(old_node)
            assert pte.node_label(new_node) == (
                f"{pte.node_label(old_node).strip()}_copy"
            )
            assert pte.node_xy(new_node) == pte.node_xy(old_node)

    copied_agent = result["element_id_map"][ids["agent"]]
    copied_generator = result["element_id_map"][ids["generator"]]
    copied_child = result["element_id_map"][ids["child"]]
    copied_cluster = result["element_id_map"][ids["cluster"]]
    copied_descriptor = state.agent_descriptors[copied_agent]
    copied_generator_descriptor = state.generator_descriptors[copied_generator]
    assert copied_descriptor["id"] == copied_agent
    assert copied_descriptor["profile"][copied_agent]["pathway"] == [
        copied_generator,
        f"Use {copied_agent}, not {ids['agent']}0",
        "Agent 1",
    ]
    assert copied_generator_descriptor["generator_contract"] == {
        "actor": copied_generator,
        "target": copied_child,
        "network": result["edge_id_map"][ids["internal_cross_edge"]],
    }
    assert state.element_import_context[copied_agent]["element"] == copied_agent
    assert copied_cluster in pte.get_layer(
        state,
        result["layer_id_map"][2],
    ).cluster_membership

    copied_edge_pairs = {
        (edge.source, edge.target, pte.edge_kind(edge))
        for edge in pte.all_edges(state)
        if edge.id in set(result["edge_id_map"].values())
    }
    expected_edge_pairs = {
        (
            result["element_id_map"][edge.source],
            result["element_id_map"][edge.target],
            pte.edge_kind(edge),
        )
        for edge in pte.all_edges(state)
        if edge.id in set(result["edge_id_map"])
    }
    assert copied_edge_pairs == expected_edge_pairs
    assert ids["external"] not in {
        endpoint
        for edge in pte.all_edges(state)
        if edge.id in set(result["edge_id_map"].values())
        for endpoint in (edge.source, edge.target)
    }

    copied_descriptor["profile"][copied_agent]["pathway"].append("copy-only")
    copied_generator_descriptor["generator_contract"]["copy_only"] = True
    pte.save_node_settings(
        state,
        copied_agent,
        label=pte.node_label(pte.get_node(state, copied_agent)),
        settings={
            **state.agent_descriptors[copied_agent],
            "narrative": "Saved only on the treatment copy",
        },
    )
    copied_layer_one = pte.get_layer(state, result["layer_id_map"][1])
    copied_layer_two = pte.get_layer(state, result["layer_id_map"][2])
    copied_layer_one.layer_meta["copy_only"] = True
    copied_layer_two.cluster_membership[copied_cluster].clear()
    pte.get_node(state, copied_agent).pos = (99.0, 101.0)

    assert state.agent_descriptors[ids["agent"]] == original_agent_descriptor
    assert state.agent_descriptors[copied_agent]["narrative"] == (
        "Saved only on the treatment copy"
    )
    assert (
        state.generator_descriptors[ids["generator"]]
        == original_generator_descriptor
    )
    assert pte.get_layer(state, 1) == original_layer_one
    assert pte.get_layer(state, 2) == original_layer_two


def test_empty_cross_layer_and_repeated_duplication_get_fresh_identities() -> None:
    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    first = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    second = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=2)
    state.cross_layer_definitions.append(
        pte.CrossLayerDefinition(
            layer_id=9,
            layer_key="cross__imported-copy-like__network",
            bottom_layer_key=pte.get_layer(state, 1).layer_key,
            top_layer_key=pte.get_layer(state, 2).layer_key,
            layer_label="Empty authored network",
            layer_meta={"agent": first.id, "generator": second.id},
        )
    )
    pte.normalize_topology_editor_state(state)

    first_result = pte.duplicate_layers(state, [1, 2])
    assert first_result["duplicated_relationship_count"] == 0
    assert first_result["duplicated_cross_layer_count"] == 1
    assert sorted(first_result["layer_id_map"].values()) == [10, 11]
    assert list(first_result["synthetic_layer_id_map"].values()) == [12]
    copied_definition = next(
        definition
        for definition in state.cross_layer_definitions
        if definition.layer_id == 12
    )
    assert copied_definition.layer_meta["agent"] == first_result[
        "element_id_map"
    ][first.id]
    assert copied_definition.layer_meta["generator"] == first_result[
        "element_id_map"
    ][second.id]

    second_result = pte.duplicate_layers(
        state,
        list(first_result["layer_id_map"].values()),
    )
    all_layer_ids = [layer.layer_id for layer in state.layer_] + [
        definition.layer_id for definition in state.cross_layer_definitions
    ]
    assert len(all_layer_ids) == len(set(all_layer_ids))
    assert min(second_result["layer_id_map"].values()) > 12
    assert len({node.id for node in pte.all_nodes(state)}) == len(
        pte.all_nodes(state)
    )
    pte.validate_topology_identity_integrity(state)


def test_custom_gapped_imported_ids_and_occupied_synthetic_ids_do_not_collide() -> None:
    first_layer = pte.layer_container(
        layer_id=2,
        layer_key="layer__copy__imported",
        layer_label="Imported lower",
    )
    second_layer = pte.layer_container(
        layer_id=11,
        layer_key="layer_011",
        layer_label="Imported upper",
    )
    agent_seven = pte.make_node(
        node_id="agent-007",
        label="Imported agent",
        kind=pte.NODE_AGENT,
        layer_id=2,
        x=-3.0,
        y=1.0,
    )
    generator_nine = pte.make_node(
        node_id="generator-009",
        label="Imported generator",
        kind=pte.NODE_GENERATOR,
        layer_id=2,
        x=0.0,
        y=1.0,
    )
    cluster_four = pte.make_node(
        node_id="cluster-004",
        label="Imported cluster",
        kind=pte.NODE_CLUSTER,
        layer_id=11,
        x=2.0,
        y=-1.0,
    )
    agent_forty_two = pte.make_node(
        node_id="agent-042",
        label="Imported child",
        kind=pte.NODE_AGENT,
        layer_id=11,
        x=3.0,
        y=-1.0,
    )
    first_layer.nodes = [agent_seven, generator_nine]
    second_layer.nodes = [cluster_four, agent_forty_two]
    second_layer.cluster_membership = {
        cluster_four.id: {agent_forty_two.id}
    }
    second_layer.edges = [
        pte.make_edge(
            cluster_four.id,
            agent_forty_two.id,
            pte.EDGE_CLUSTER_MEMBERSHIP,
        )
    ]
    first_layer.edges = [
        pte.make_edge(
            generator_nine.id,
            agent_forty_two.id,
            pte.EDGE_CROSS_LAYER,
            data={"synthetic_layer_key": "cross__occupied__050"},
        )
    ]
    state = pte.TopologyEditorState(
        layer_=[first_layer, second_layer],
        cross_layer_definitions=[
            pte.CrossLayerDefinition(
                layer_id=50,
                layer_key="cross__occupied__050",
                bottom_layer_key=first_layer.layer_key,
                top_layer_key=second_layer.layer_key,
            )
        ],
        agent_descriptors={
            agent_seven.id: pte.default_agent_settings(agent_seven.id),
            agent_forty_two.id: pte.default_agent_settings(
                agent_forty_two.id
            ),
        },
        generator_descriptors={
            generator_nine.id: pte.default_generator_settings(
                generator_nine.id
            )
        },
        active_layer_id=2,
        visible_layer_ids={2, 11},
        selected_element_id=agent_seven.id,
        next_layer_id=51,
        next_agent_id=43,
        agent_id_padding_width=3,
        next_generator_id=10,
        next_cluster_id=5,
    )
    pte.normalize_topology_editor_state(state)
    pte.validate_topology_identity_integrity(state)

    result = pte.duplicate_layers(state, [2, 11])

    assert result["layer_id_map"] == {2: 51, 11: 52}
    assert result["synthetic_layer_id_map"] == {50: 53}
    assert result["element_id_map"] == {
        "agent-007": "agent-043",
        "generator-009": "generator-010",
        "cluster-004": "cluster-005",
        "agent-042": "agent-044",
    }
    assert len({node.id for node in pte.all_nodes(state)}) == 8
    pte.validate_topology_identity_integrity(state)


@pytest.mark.parametrize(
    "corrupt",
    [
        "duplicate_element",
        "dangling_edge",
        "descriptor_mismatch",
        "allocator_collision",
    ],
)
def test_invalid_source_rejects_duplication_atomically(corrupt: str) -> None:
    state = pte.build_empty_topology_state()
    agent = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    layer = pte.get_layer(state, 1)
    if corrupt == "duplicate_element":
        layer.nodes.append(deepcopy(agent))
    elif corrupt == "dangling_edge":
        layer.edges.append(
            pte.make_edge(agent.id, "agent-999", pte.EDGE_WITHIN_LAYER)
        )
    elif corrupt == "descriptor_mismatch":
        state.agent_descriptors[agent.id]["id"] = "agent-999"
    elif corrupt == "allocator_collision":
        state.next_agent_id = 1
    before = deepcopy(state)

    with pytest.raises(pte.TopologyValidationError):
        pte.duplicate_layers(state, [1])

    assert state == before


def test_duplicate_round_trips_through_unified_network_export_import() -> None:
    state, _ids = _seed_connected_topology()
    result = pte.duplicate_layers(state, [1, 2])

    payload = pte.to_unified_network_json(deepcopy(state))
    restored = pte.from_unified_network_json(payload)

    assert len(payload["isolated_layers"]) == 5
    assert len(payload["cross_layers"]) == 3
    assert len(restored.layer_) == 5
    assert len(restored.cross_layer_definitions) == 3
    assert any(
        definition.bottom_layer_key
        == result["layer_key_map"][pte.get_layer(state, 1).layer_key]
        and definition.top_layer_key
        == result["layer_key_map"][pte.get_layer(state, 2).layer_key]
        for definition in restored.cross_layer_definitions
    )
    pte.validate_topology_identity_integrity(restored)


def test_validator_requires_counters_above_highest_canonical_suffix() -> None:
    state = pte.build_empty_topology_state()
    agent = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    layer = pte.get_layer(state, 1)
    old_agent_id = agent.id
    layer.nodes[0].id = "agent-007"
    state.agent_descriptors["agent-007"] = state.agent_descriptors.pop(
        old_agent_id
    )
    state.agent_descriptors["agent-007"]["id"] = "agent-007"
    layer.node_form["agent-007"] = layer.node_form.pop(old_agent_id)
    layer.node_form["agent-007"]["id"] = "agent-007"
    state.next_agent_id = 7

    with pytest.raises(pte.TopologyValidationError, match="counter is stale"):
        pte.validate_topology_identity_integrity(state)

    state.next_agent_id = 8
    pte.validate_topology_identity_integrity(state)


def _named_generator_cluster_topology() -> tuple[pte.TopologyEditorState, dict[str, str]]:
    """One named generator, one named cluster and one named child agent."""

    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    generator = pte.add_node(
        state,
        kind=pte.NODE_GENERATOR,
        layer_id=1,
        label="Flood Warning",
    )
    cluster = pte.add_cluster(state, layer_id=2, agent_count=1)
    pte.set_node_label(cluster, "Cluster 2")
    child = pte.child_agents_for_cluster(state, cluster.id)[0]
    pte.set_node_label(child, "Resident")
    return state, {
        "generator": generator.id,
        "cluster": cluster.id,
        "child": child.id,
    }


def test_duplicate_layers_gives_copies_distinct_copy_names() -> None:
    state, ids = _named_generator_cluster_topology()

    first = pte.duplicate_layers(state, [1, 2])

    first_copy = {
        role: first["element_id_map"][element_id]
        for role, element_id in ids.items()
    }
    assert pte.node_label(pte.get_node(state, first_copy["generator"])) == (
        "Flood Warning_copy"
    )
    assert pte.node_label(pte.get_node(state, first_copy["cluster"])) == (
        "Cluster 2_copy"
    )
    assert pte.node_label(pte.get_node(state, first_copy["child"])) == (
        "Resident_copy"
    )
    # The originals keep their authored names and still resolve.
    assert pte.node_label(pte.get_node(state, ids["generator"])) == "Flood Warning"
    assert pte.node_label(pte.get_node(state, ids["cluster"])) == "Cluster 2"
    assert pte.node_label(pte.get_node(state, ids["child"])) == "Resident"

    # Duplicating the original again moves to _copy_2 because _copy is taken.
    second = pte.duplicate_layers(state, [1, 2])
    second_copy = {
        role: second["element_id_map"][element_id]
        for role, element_id in ids.items()
    }
    assert pte.node_label(pte.get_node(state, second_copy["generator"])) == (
        "Flood Warning_copy_2"
    )
    assert pte.node_label(pte.get_node(state, second_copy["child"])) == (
        "Resident_copy_2"
    )
    pte.validate_topology_identity_integrity(state)


def test_copy_names_are_independent_and_survive_round_trip() -> None:
    state, ids = _named_generator_cluster_topology()
    first = pte.duplicate_layers(state, [1, 2])
    second = pte.duplicate_layers(state, [1, 2])
    first_copy = first["element_id_map"][ids["child"]]
    second_copy = second["element_id_map"][ids["child"]]

    pte.set_node_label(pte.get_node(state, first_copy), "Resident Renamed")
    pte.set_node_label(pte.get_node(state, ids["child"]), "Resident Primary")

    assert pte.node_label(pte.get_node(state, first_copy)) == "Resident Renamed"
    assert pte.node_label(pte.get_node(state, ids["child"])) == "Resident Primary"
    assert pte.node_label(pte.get_node(state, second_copy)) == "Resident_copy_2"

    # Copies persist with their names through the saved-design round trip.
    payload = pte.to_unified_network_json(deepcopy(state))
    restored = pte.from_unified_network_json(payload)
    labels = {
        node.id: pte.node_label(node) for node in pte.all_nodes(restored)
    }
    assert labels[ids["child"]] == "Resident Primary"
    assert labels[first_copy] == "Resident Renamed"
    assert labels[second_copy] == "Resident_copy_2"
    pte.validate_topology_identity_integrity(restored)


def test_copy_membership_and_edges_target_the_copied_ids() -> None:
    state, ids = _named_generator_cluster_topology()
    pte.add_directed_edge(state, ids["generator"], ids["child"])

    result = pte.duplicate_layers(state, [1, 2])

    copy_generator = result["element_id_map"][ids["generator"]]
    copy_child = result["element_id_map"][ids["child"]]
    copy_cluster = result["element_id_map"][ids["cluster"]]
    assert pte.edge_exists(state, copy_generator, copy_child, kind=pte.EDGE_CROSS_LAYER)
    copy_layer = pte.get_layer(state, result["layer_id_map"][2])
    assert copy_layer.cluster_membership[copy_cluster] == {copy_child}
    # Originals keep their own relationship endpoints.
    assert pte.edge_exists(state, ids["generator"], ids["child"], kind=pte.EDGE_CROSS_LAYER)
    assert pte.get_layer(state, 2).cluster_membership[ids["cluster"]] == {ids["child"]}


def test_copy_names_skip_taken_labels_and_fallback_labels_use_ids() -> None:
    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    resident = pte.add_node(
        state, kind=pte.NODE_AGENT, layer_id=1, label="Resident"
    )
    squatter = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=2)
    pte.set_node_label(squatter, "Resident_copy")

    result = pte.duplicate_layers(state, [1])

    assert pte.node_label(
        pte.get_node(state, result["element_id_map"][resident.id])
    ) == "Resident_copy_2"

    # A blank saved label falls back to the source ID for the copy name.
    blank_state = pte.build_empty_topology_state()
    blank = pte.add_node(
        blank_state, kind=pte.NODE_AGENT, layer_id=1, label="  "
    )
    blank_result = pte.duplicate_layers(blank_state, [1])
    blank_copy = blank_result["element_id_map"][blank.id]
    assert pte.node_label(pte.get_node(blank_state, blank_copy)) == (
        f"{blank.id}_copy"
    )
    # The blank original still displays as its ID on the canvas.
    captions = pte._figure_node_text_by_id(pte.build_topology_figure(blank_state))
    assert captions[blank.id] == blank.id
    assert captions[blank_copy] == f"{blank.id}_copy"
