"""Knowledge graph construction with NetworkX."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from core.models import Entity, Relationship
from graph.entity_resolver import ResolutionResult, make_node_id, normalize_name, resolve_entities

MAX_EVIDENCE_PER_EDGE = 3


@dataclass
class BuildReport:
    """What happened while the graph was built."""
    entity_mentions: int = 0
    nodes: int = 0
    merged_mentions: int = 0
    relationship_mentions: int = 0
    edges: int = 0
    merged_relationships: int = 0
    skipped_relationships: int = 0


class KnowledgeGraph:
    """A directed multigraph: nodes are entities, edges are typed relationships.

    The wrapped :class:`networkx.MultiDiGraph` is available as ``.graph``.  All
    attributes are plain strings/numbers so the graph can be written to GraphML.
    """

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.report = BuildReport()

    # ------------------------------------------------------------- construction
    @classmethod
    def build(cls, entities: list[Entity], relationships: list[Relationship]) -> "KnowledgeGraph":
        kg = cls()
        resolution = resolve_entities(entities)
        kg.report.entity_mentions = len(entities)
        kg.report.merged_mentions = resolution.merged_mentions
        for node in resolution.nodes:
            kg.graph.add_node(
                node.node_id, label=node.label, entity_type=node.entity_type,
                aliases="; ".join(node.aliases), sources="; ".join(node.sources),
                description=node.description, mentions=node.mentions,
                **({"confidence": node.confidence} if node.confidence is not None else {}),
            )
        kg.report.relationship_mentions = len(relationships)
        for rel in relationships:
            kg._add_relationship(rel, resolution)
        kg.report.nodes = kg.graph.number_of_nodes()
        kg.report.edges = kg.graph.number_of_edges()
        return kg

    def _endpoint(self, name: str, etype: str, resolution: ResolutionResult) -> str | None:
        node_id = resolution.node_id_for(name, etype)
        if node_id is None and normalize_name(name):
            node_id = make_node_id(etype, normalize_name(name))   # endpoint missing from entity list
            if node_id not in self.graph:
                self.graph.add_node(node_id, label=name, entity_type=etype, aliases="",
                                    sources="", description="", mentions=0)
        return node_id

    def _add_relationship(self, rel: Relationship, resolution: ResolutionResult) -> None:
        source = self._endpoint(rel.source_entity, rel.source_type, resolution)
        target = self._endpoint(rel.target_entity, rel.target_type, resolution)
        if not source or not target or source == target:
            self.report.skipped_relationships += 1
            return
        if self.graph.has_edge(source, target, key=rel.relation_type):
            data = self.graph[source][target][rel.relation_type]
            data["weight"] += 1
            evidence = [e for e in data["evidence"].split(" | ") if e]
            if rel.evidence and rel.evidence not in evidence and len(evidence) < MAX_EVIDENCE_PER_EDGE:
                evidence.append(rel.evidence)
            data["evidence"] = " | ".join(evidence)
            sources = set(filter(None, data["sources"].split("; "))) | {rel.source_document}
            data["sources"] = "; ".join(sorted(sources))
            if rel.confidence is not None:
                data["confidence"] = max(data.get("confidence", 0.0), rel.confidence)
            self.report.merged_relationships += 1
            return
        attrs = dict(relation=rel.relation_type, evidence=rel.evidence, sources=rel.source_document,
                     weight=1, method=rel.method)
        if rel.confidence is not None:
            attrs["confidence"] = rel.confidence
        self.graph.add_edge(source, target, key=rel.relation_type, **attrs)

    # ----------------------------------------------------------------- helpers
    @property
    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    def label(self, node_id: str) -> str:
        return self.graph.nodes[node_id].get("label", node_id)

    def degree(self, node_id: str) -> int:
        """Number of connections (in + out)."""
        return self.graph.degree(node_id)

    def subgraph_by_types(self, entity_types) -> nx.MultiDiGraph:
        """Subgraph that keeps only nodes whose type is in ``entity_types``."""
        wanted = set(entity_types)
        keep = [n for n, d in self.graph.nodes(data=True) if d.get("entity_type") in wanted]
        return self.graph.subgraph(keep).copy()
