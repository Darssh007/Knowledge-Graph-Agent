"""Graph statistics."""
from __future__ import annotations

from collections import Counter

import networkx as nx

from graph.knowledge_graph import KnowledgeGraph


def graph_statistics(kg: KnowledgeGraph, top_n: int = 5) -> dict:
    """Basic statistics about a knowledge graph (all values are plain Python types)."""
    g = kg.graph
    n, m = g.number_of_nodes(), g.number_of_edges()
    simple = nx.Graph(g)    # collapses parallel edges / direction for structural measures
    components = nx.number_connected_components(simple) if n else 0
    top = sorted(g.nodes, key=lambda x: (-g.degree(x), g.nodes[x]["label"].lower()))[:top_n]
    return {
        "nodes": n,
        "edges": m,
        "density": round(nx.density(g), 4) if n > 1 else 0.0,
        "average_degree": round(2 * m / n, 2) if n else 0.0,
        "connected_components": components,
        "isolated_nodes": sum(1 for x in g if g.degree(x) == 0),
        "entity_type_counts": dict(Counter(d["entity_type"] for _, d in g.nodes(data=True))),
        "relation_type_counts": dict(Counter(d["relation"] for _, _, d in g.edges(data=True))),
        "most_connected": [
            {"id": x, "name": g.nodes[x]["label"], "type": g.nodes[x]["entity_type"], "degree": g.degree(x)}
            for x in top
        ],
    }
