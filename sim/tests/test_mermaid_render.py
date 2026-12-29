from __future__ import annotations

from copy import deepcopy

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs.mermaid_render import (
    MermaidRenderRequest,
    build_topology_sequence_mermaid,
    render_topology_sequence_mermaid,
    topology_sequence_element_ids,
    topology_sequence_layer_pairs,
    topology_sequence_owner_pairs,
)


def _diagram_state() -> tuple[pte.TopologyEditorState, dict[str, pte.StreamlitFlowNode]]:
    state = pte.build_empty_topology_state()
    layer_one = pte.get_layer(state, 1)
    layer_one.layer_label = "Analyst: Layer"
    layer_two = pte.add_layer(state)
    layer_two.layer_label = "Generator / Layer"
    analyst = pte.add_node(
        state,
        layer_id=1,
        kind=pte.NODE_AGENT,
        label="Crime Analyst",
    )
    local_generator = pte.add_node(
        state,
        layer_id=1,
        kind=pte.NODE_GENERATOR,
        label="Local Generator",
    )
    remote_generator = pte.add_node(
        state,
        layer_id=2,
        kind=pte.NODE_GENERATOR,
        label="Remote Generator",
    )
    pte.add_directed_edge(state, analyst.id, local_generator.id)
    pte.add_directed_edge(state, local_generator.id, remote_generator.id)
    layer_one.edge_metadata[f"{local_generator.id}->{remote_generator.id}"] = {
        "reasoning": "Send: patrol / guidance; now",
    }
    return state, {
        "analyst": analyst,
        "local_generator": local_generator,
        "remote_generator": remote_generator,
    }


def _seven_layer_state() -> tuple[pte.TopologyEditorState, list[tuple[str, str]]]:
    state = pte.build_empty_topology_state()
    for _ in range(6):
        pte.add_layer(state)

    analyst = pte.add_node(
        state,
        layer_id=1,
        kind=pte.NODE_AGENT,
        label="Crime Analyst",
    )
    generator_one = pte.add_node(
        state,
        layer_id=2,
        kind=pte.NODE_GENERATOR,
        label="Government Generator",
    )
    generator_two = pte.add_node(
        state,
        layer_id=2,
        kind=pte.NODE_GENERATOR,
        label="Police Patrol Generator",
    )
    cohort_three = pte.add_cluster(state, layer_id=3, agent_count=2)
    cohort_four = pte.add_cluster(state, layer_id=4, agent_count=2)
    cohort_five = pte.add_cluster(state, layer_id=5, agent_count=2)
    cohort_six_a = pte.add_cluster(state, layer_id=6, agent_count=2)
    cohort_six_b = pte.add_cluster(state, layer_id=6, agent_count=2)
    police = pte.add_node(
        state,
        layer_id=7,
        kind=pte.NODE_GENERATOR,
        label="Police Generator",
    )

    edge_pairs = [
        (analyst.id, generator_one.id),
        (analyst.id, generator_two.id),
        (generator_one.id, cohort_three.id),
        (generator_one.id, cohort_four.id),
        (generator_one.id, cohort_five.id),
        (generator_two.id, cohort_five.id),
        (generator_one.id, cohort_six_a.id),
        (generator_one.id, cohort_six_b.id),
        (generator_two.id, cohort_six_a.id),
        (generator_two.id, cohort_six_b.id),
        (cohort_six_a.id, cohort_six_b.id),
        (cohort_six_b.id, cohort_six_a.id),
        (cohort_five.id, police.id),
        (police.id, analyst.id),
    ]
    for source_id, target_id in edge_pairs:
        pte.add_directed_edge(state, source_id, target_id)

    state.visible_layer_ids = {1, 2}
    state.collapsed_by_layer = {
        3: {cohort_three.id},
        4: {cohort_four.id},
        5: {cohort_five.id},
        6: {cohort_six_a.id, cohort_six_b.id},
    }
    police.hidden = True
    return state, edge_pairs


def _dense_cluster_state() -> tuple[
    pte.TopologyEditorState,
    pte.StreamlitFlowNode,
    pte.StreamlitFlowNode,
]:
    state = pte.build_empty_topology_state()
    layer_one = pte.get_layer(state, 1)
    layer_one.layer_label = "Layer Employer"
    layer_two = pte.add_layer(state)
    layer_two.layer_label = "Layer Employee"
    employer = pte.add_cluster(state, layer_id=1, agent_count=1)
    employee = pte.add_cluster(state, layer_id=2, agent_count=1)

    def extend_cluster(
        layer: pte.layer_container,
        cluster: pte.StreamlitFlowNode,
        target_count: int,
    ) -> None:
        for _ in range(target_count - len(layer.cluster_membership[cluster.id])):
            child = pte.add_node(
                state,
                layer_id=layer.layer_id,
                kind=pte.NODE_AGENT,
            )
            child.data["cluster_parent_id"] = cluster.id
            layer.cluster_membership[cluster.id].add(child.id)
            layer.edges.append(
                pte.make_edge(
                    cluster.id,
                    child.id,
                    pte.EDGE_CLUSTER_MEMBERSHIP,
                )
            )

    extend_cluster(layer_one, employer, 40)
    extend_cluster(layer_two, employee, 100)
    pte.set_node_label(employer, "Employer Cluster")
    pte.set_node_label(employee, "Employee Cluster")
    employer_children = sorted(layer_one.cluster_membership[employer.id])
    employee_children = sorted(layer_two.cluster_membership[employee.id])

    employer_internal = [
        (source, target)
        for source in employer_children
        for target in employer_children
        if source != target
    ][:80]
    employee_internal = [
        (source, target)
        for source in employee_children
        for target in employee_children
        if source != target
    ][:599]
    employer_to_employee = [
        (source, target)
        for source in employer_children
        for target in employee_children
    ][:1673]
    employee_to_employer = [
        (source, target)
        for source in employee_children
        for target in employer_children
    ][:1673]

    for source, target in employer_internal:
        layer_one.edges.append(
            pte.make_edge(source, target, pte.EDGE_WITHIN_LAYER)
        )
    for source, target in employer_to_employee:
        layer_one.edges.append(
            pte.make_edge(source, target, pte.EDGE_CROSS_LAYER)
        )
    for source, target in employee_internal:
        layer_two.edges.append(
            pte.make_edge(source, target, pte.EDGE_WITHIN_LAYER)
        )
    for source, target in employee_to_employer:
        layer_two.edges.append(
            pte.make_edge(source, target, pte.EDGE_CROSS_LAYER)
        )
    return state, employer, employee


def test_builds_skill_compatible_participants_and_messages() -> None:
    state, _nodes = _diagram_state()

    source = build_topology_sequence_mermaid(state)

    assert source.splitlines() == [
        "sequenceDiagram",
        "    participant L1 as Analyst Layer - Crime Analyst, Local Generator",
        "    participant L2 as Generator Layer - Remote Generator",
        "    L1->>L1: Internal - Crime Analyst to Local Generator",
        "    L1->>L2: Send patrol guidance now",
    ]
    message_lines = [line for line in source.splitlines() if "->>" in line]
    assert all(line.count(":") == 1 for line in message_lines)
    assert "-->>" not in source


def test_full_system_ignores_visible_layers_collapsed_clusters_and_hidden_nodes() -> None:
    state, edge_pairs = _seven_layer_state()

    source = build_topology_sequence_mermaid(state)

    assert [
        line.split(" as ", 1)[0].strip()
        for line in source.splitlines()
        if line.strip().startswith("participant ")
    ] == [f"participant L{layer_id}" for layer_id in range(1, 8)]
    assert source.count("->>") == len(edge_pairs)
    assert "Police Generator" in source
    assert "Agent 002" not in source
    assert "Agent 003" not in source
    assert "L6->>L6" in source
    assert "L7->>L1" in source


def test_dense_topology_auto_aggregates_all_edges_by_directional_cluster_pair() -> None:
    state, employer, employee = _dense_cluster_state()

    result = render_topology_sequence_mermaid(state)

    assert result.abstraction_level == "cluster"
    assert result.total_edge_count == 4025
    assert result.represented_edge_count == 4025
    assert result.displayed_edge_count == 4025
    assert result.total_message_count == 4
    assert result.displayed_message_count == 4
    assert result.page_count == 1
    assert "L1->>L1: Internal - 80 authored connections within Employer Cluster" in result.source
    assert "L1->>L2: 1,673 authored connections - Employer Cluster to Employee Cluster" in result.source
    assert "L2->>L1: 1,673 authored connections - Employee Cluster to Employer Cluster" in result.source
    assert "L2->>L2: Internal - 599 authored connections within Employee Cluster" in result.source
    assert topology_sequence_layer_pairs(state) == ((1, 1), (1, 2), (2, 2))
    assert topology_sequence_owner_pairs(state, (1, 2)) == (
        (employer.id, employee.id),
    )


def test_auto_falls_back_to_layer_bundles_when_owner_pairs_exceed_budget() -> None:
    state = pte.build_empty_topology_state()
    pte.add_layer(state)
    sources = [
        pte.add_node(state, layer_id=1, kind=pte.NODE_AGENT)
        for _ in range(8)
    ]
    targets = [
        pte.add_node(state, layer_id=2, kind=pte.NODE_AGENT)
        for _ in range(8)
    ]
    layer_one = pte.get_layer(state, 1)
    for source in sources:
        for target in targets:
            layer_one.edges.append(
                pte.make_edge(source.id, target.id, pte.EDGE_CROSS_LAYER)
            )

    result = render_topology_sequence_mermaid(state)

    assert result.abstraction_level == "layer"
    assert result.represented_edge_count == 64
    assert result.total_message_count == 1
    assert "64 authored connections - Layer 1 to Layer 2" in result.source


def test_dense_drilldowns_paginate_exact_edges_without_loss_or_duplicates() -> None:
    state, employer, employee = _dense_cluster_state()
    request = MermaidRenderRequest(
        scope="cluster_pair",
        layer_pair=(1, 2),
        owner_pair=(employer.id, employee.id),
    )
    first_page = render_topology_sequence_mermaid(state, request)

    assert first_page.abstraction_level == "exact"
    assert first_page.represented_edge_count == 3346
    assert first_page.total_message_count == 3346
    assert first_page.displayed_message_count == 50
    assert first_page.page_count == 67

    displayed_edges = 0
    message_lines: list[str] = []
    for page in range(1, first_page.page_count + 1):
        result = render_topology_sequence_mermaid(
            state,
            MermaidRenderRequest(
                scope="cluster_pair",
                layer_pair=(1, 2),
                owner_pair=(employer.id, employee.id),
                page=page,
            ),
        )
        displayed_edges += result.displayed_edge_count
        message_lines.extend(
            line for line in result.source.splitlines() if "->>" in line
        )

    assert displayed_edges == 3346
    assert len(message_lines) == 3346
    assert len(set(message_lines)) == 3346

    element_id = topology_sequence_element_ids(state)[0]
    element_result = render_topology_sequence_mermaid(
        state,
        MermaidRenderRequest(scope="element", element_id=element_id),
    )
    assert element_result.abstraction_level == "exact"
    assert 0 < element_result.represented_edge_count < 4025


def test_aliases_truncate_large_layers_without_dropping_edge_endpoints() -> None:
    state = pte.build_empty_topology_state()
    nodes = [
        pte.add_node(
            state,
            kind=pte.NODE_AGENT,
            label=f"Agent {index}",
        )
        for index in range(1, 6)
    ]
    pte.add_directed_edge(state, nodes[3].id, nodes[4].id)

    source = build_topology_sequence_mermaid(state)

    assert "Layer 1 - Agent 1, Agent 2, Agent 3, and 2 more" in source
    assert "L1->>L1: Internal - Agent 4 to Agent 5" in source


def test_synthetic_cross_layer_edges_are_rendered_once_without_participants() -> None:
    state, nodes = _diagram_state()
    source_layer = pte.get_layer(state, 1)
    folded_edge = next(
        edge
        for edge in source_layer.edges
        if str(edge.source) == nodes["local_generator"].id
        and str(edge.target) == nodes["remote_generator"].id
    )
    synthetic = pte.layer_container(
        layer_id=3,
        layer_kind="cross_layer_synthetic",
        layer_label="Synthetic layer",
        edges=[deepcopy(folded_edge)],
    )
    state.layer_.append(synthetic)

    source = build_topology_sequence_mermaid(state)

    assert "participant L3" not in source
    assert source.count("L1->>L2") == 1


def test_mermaid_generation_does_not_mutate_topology_or_presentation_state() -> None:
    state, _edge_pairs = _seven_layer_state()
    state.selected_element_id = next(iter(pte.node_by_id(state)))
    before_signature = pte.topology_render_signature(state)
    before_state = deepcopy(state)

    render_topology_sequence_mermaid(
        state,
        MermaidRenderRequest(scope="layer_pair", layer_pair=(1, 2)),
    )

    assert state == before_state
    assert pte.topology_render_signature(state) == before_signature


def test_empty_state_returns_valid_empty_sequence_source() -> None:
    state = pte.TopologyEditorState()

    assert build_topology_sequence_mermaid(state) == "sequenceDiagram"
