"""Search and query operations over a :class:`KnowledgeGraph`."""
from __future__ import annotations

from difflib import SequenceMatcher

import networkx as nx

from graph.analysis import graph_statistics
from graph.entity_resolver import normalize_name
from graph.knowledge_graph import KnowledgeGraph


class QueryEngine:
    """Read-only helper used by the Search/Explorer pages and by other modules."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg
        self.graph = kg.graph

    # ------------------------------------------------------------------ search
    def search(self, query: str, entity_types=None, limit: int = 20) -> list[dict]:
        """Find entities by name (exact > prefix > substring > alias > fuzzy)."""
        q = normalize_name(query)
        if not q:
            return []
        results = []
        for node_id, data in self.graph.nodes(data=True):
            if entity_types and data["entity_type"] not in entity_types:
                continue
            names = [normalize_name(data["label"])] + [normalize_name(a) for a in data.get("aliases", "").split("; ") if a]
            score = 0.0
            for name in names:
                if name == q:
                    score = max(score, 1.0)
                elif name.startswith(q):
                    score = max(score, 0.9)
                elif q in name:
                    score = max(score, 0.75)
                else:
                    ratio = SequenceMatcher(None, q, name).ratio()
                    if ratio >= 0.75:
                        score = max(score, 0.5 * ratio)
            if score:
                results.append({
                    "id": node_id, "name": data["label"], "type": data["entity_type"],
                    "degree": self.graph.degree(node_id), "score": round(score, 2),
                })
        results.sort(key=lambda r: (-r["score"], -r["degree"], r["name"].lower()))
        return results[:limit]

    # ----------------------------------------------------------------- profile
    def profile(self, node_id: str) -> dict:
        """Everything known about one entity, including all of its relationships."""
        if node_id not in self.graph:
            raise KeyError(f"Unknown entity: {node_id}")
        data = self.graph.nodes[node_id]
        connections = []
        for _, other, edge in self.graph.out_edges(node_id, data=True):
            connections.append(self._connection("outgoing", edge, other))
        for other, _, edge in self.graph.in_edges(node_id, data=True):
            connections.append(self._connection("incoming", edge, other))
        connections.sort(key=lambda c: (c["relation"], c["other_name"].lower()))
        return {
            "id": node_id, "name": data["label"], "type": data["entity_type"],
            "description": data.get("description", ""),
            "aliases": [a for a in data.get("aliases", "").split("; ") if a],
            "sources": [s for s in data.get("sources", "").split("; ") if s],
            "degree": self.graph.degree(node_id),
            "in_degree": self.graph.in_degree(node_id),
            "out_degree": self.graph.out_degree(node_id),
            "connections": connections,
        }

    def _connection(self, direction: str, edge: dict, other: str) -> dict:
        info = self.graph.nodes[other]
        return {
            "direction": direction, "relation": edge["relation"], "other_id": other,
            "other_name": info["label"], "other_type": info["entity_type"],
            "evidence": edge.get("evidence", ""), "confidence": edge.get("confidence"),
            "weight": edge.get("weight", 1),
        }

    def neighbors(self, node_id: str) -> list[dict]:
        """Distinct connected entities (either direction)."""
        ids = set(self.graph.successors(node_id)) | set(self.graph.predecessors(node_id))
        return sorted(
            ({"id": i, "name": self.graph.nodes[i]["label"], "type": self.graph.nodes[i]["entity_type"],
              "degree": self.graph.degree(i)} for i in ids),
            key=lambda r: r["name"].lower())

    # -------------------------------------------------------------------- paths
    def shortest_path(self, source_id: str, target_id: str) -> list[dict] | None:
        """Shortest path ignoring edge direction, as a list of hops; ``None`` if unconnected."""
        undirected = self.graph.to_undirected(as_view=True)
        try:
            nodes = nx.shortest_path(undirected, source_id, target_id)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        hops = []
        for a, b in zip(nodes, nodes[1:]):
            if self.graph.has_edge(a, b):
                rel, arrow = next(iter(self.graph[a][b].values()))["relation"], "->"
            else:
                rel, arrow = next(iter(self.graph[b][a].values()))["relation"], "<-"
            hops.append({"from": self.kg.label(a), "relation": rel, "arrow": arrow, "to": self.kg.label(b)})
        return hops

    def ego_nodes(self, node_id: str, radius: int = 1) -> set[str]:
        """Nodes within ``radius`` hops of ``node_id`` (direction ignored)."""
        return set(nx.ego_graph(self.graph.to_undirected(as_view=True), node_id, radius=radius).nodes)

    def statistics(self) -> dict:
        return graph_statistics(self.kg)
