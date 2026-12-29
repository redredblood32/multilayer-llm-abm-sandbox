"""Variable connectivity shared by pathway displays and research exports."""
from itertools import combinations

import networkx as nx

from pre_simulation.shared.contracts.profile_variable_contract import normalize_variable_names


def build_variable_projection(items, variable_names):
    """Retained hyperedges become cliques; isolated canonical variables remain."""
    variables = normalize_variable_names(variable_names)
    graph = nx.Graph()
    graph.add_nodes_from(variables)
    known = set(variables)
    for item in items or []:
        if item.get("kind") == "edge":
            source, target = item.get("source_var"), item.get("target_var")
            if source in known and target in known and source != target:
                graph.add_edge(source, target)
        elif item.get("kind") == "pathway":
            members = sorted({value for value in item.get("variables", []) if value in known})
            graph.add_edges_from(combinations(members, 2))
    return graph


def connection_density(items, variable_names):
    graph = build_variable_projection(items, variable_names)
    count = graph.number_of_nodes()
    possible = count * (count - 1) // 2
    connected = graph.number_of_edges()
    return {"variable_count": count, "connected_pair_count": connected,
            "possible_pair_count": possible,
            "density_percent": 100.0 * connected / possible if possible else None}
