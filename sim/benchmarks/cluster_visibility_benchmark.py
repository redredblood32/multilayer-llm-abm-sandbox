"""Synthetic deterministic fixture for window rendering tests."""
from pathlib import Path
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
INTERFACE = Path(__file__).resolve().parents[1] / "simulation_engine/interface_designs/interface_v0.0004_1.py"


def synthetic_state(n: int, degree: int = 4):
    """Five layers, twenty agents/cluster, deterministic local and cross edges."""
    layers = [pte.layer_container(layer_id=i + 1, layer_key=f"layer_{i+1}", layer_label=f"Layer {i+1}") for i in range(5)]
    state = pte.TopologyEditorState(layer_=layers, visible_layer_ids=set(range(1, 6)), active_layer_id=1)
    agents = []
    for index in range(n):
        layer = layers[(index // 20) % 5]
        cluster_id = f"cluster-{index // 20 + 1:05d}"
        if index % 20 == 0:
            layer.nodes.append(pte.make_node(node_id=cluster_id, kind=pte.NODE_CLUSTER, layer_id=layer.layer_id, label=cluster_id, x=float(index // 100) * 4, y=0))
            layer.cluster_membership[cluster_id] = set()
        agent_id = f"agent-{index+1:05d}"
        node = pte.make_node(node_id=agent_id, kind=pte.NODE_AGENT, layer_id=layer.layer_id, label=agent_id, x=float(index // 100) * 4 + (index % 5) / 4, y=float(index % 20) / 4)
        layer.nodes.append(node)
        agents.append(node)
        layer.cluster_membership[cluster_id].add(agent_id)
        layer.edges.append(pte.make_edge(cluster_id, agent_id, pte.EDGE_CLUSTER_MEMBERSHIP))
        state.agent_descriptors[agent_id] = {"public_description": f"Resident {index}: " + "representative text " * 100, "profile": {"age": 20 + index % 60}}
    for index, source in enumerate(agents):
        layer = layers[pte.node_layer_id(source) - 1]
        offsets = list(range(1, degree)) + [20]
        for offset in offsets:
            target = agents[(index + offset) % n]
            kind = pte.EDGE_WITHIN_LAYER if pte.node_layer_id(source) == pte.node_layer_id(target) else pte.EDGE_CROSS_LAYER
            layer.edges.append(pte.make_edge(source.id, target.id, kind))
    pte.normalize_topology_editor_state(state)
    state.selected_element_id = "agent-00001"
    return state
