"""Export the graph and the extraction results."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx

from core.models import Document, Entity, Relationship
from graph.analysis import graph_statistics
from graph.knowledge_graph import KnowledgeGraph

ENTITY_COLUMNS = ["name", "entity_type", "source_document", "page", "description", "confidence", "method", "chunk_id"]
RELATIONSHIP_COLUMNS = ["source_entity", "source_type", "relation_type", "target_entity", "target_type",
                        "evidence", "source_document", "page", "confidence", "method", "chunk_id"]


def graphml_bytes(kg: KnowledgeGraph) -> bytes:
    """The graph as GraphML (opens in Gephi, yEd, Cytoscape ...)."""
    buffer = io.BytesIO()
    nx.write_graphml(kg.graph, buffer, encoding="utf-8")
    return buffer.getvalue()


def graph_dict(kg: KnowledgeGraph) -> dict:
    """The graph as a JSON-serialisable dict."""
    g = kg.graph
    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
        },
        "nodes": [{"id": n, **d} for n, d in g.nodes(data=True)],
        "edges": [{"source": u, "target": v, **d} for u, v, d in g.edges(data=True)],
    }


def graph_json(kg: KnowledgeGraph) -> str:
    return json.dumps(graph_dict(kg), indent=2, ensure_ascii=False)


def _csv(rows: list[dict], columns: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
    return buffer.getvalue()


def entities_csv(entities: list[Entity]) -> str:
    return _csv([e.to_dict() for e in entities], ENTITY_COLUMNS)


def relationships_csv(relationships: list[Relationship]) -> str:
    return _csv([r.to_dict() for r in relationships], RELATIONSHIP_COLUMNS)


def build_report_markdown(kg: KnowledgeGraph, documents: list[Document],
                          entities: list[Entity], relationships: list[Relationship],
                          warnings: list[str] | None = None) -> str:
    """A short human-readable summary of one analysis run."""
    stats = graph_statistics(kg, top_n=10)
    lines = [
        "# Knowledge Graph Report", "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", "",
        "## Summary", "",
        f"- Documents: {len(documents)}",
        f"- Entity mentions extracted: {len(entities)}",
        f"- Relationship mentions extracted: {len(relationships)}",
        f"- Graph nodes: {stats['nodes']}  |  Graph edges: {stats['edges']}",
        f"- Density: {stats['density']}  |  Average degree: {stats['average_degree']}",
        f"- Connected components: {stats['connected_components']}", "",
        "## Documents", "",
    ]
    lines += [f"- {d.name} ({d.file_type.upper()}, {d.page_count} page(s), {d.char_count:,} characters)" for d in documents]
    lines += ["", "## Entities by type", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(stats["entity_type_counts"].items())]
    lines += ["", "## Relationships by type", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(stats["relation_type_counts"].items())] or ["- none"]
    lines += ["", "## Most connected entities", "", "| Entity | Type | Connections |", "|---|---|---|"]
    lines += [f"| {m['name']} | {m['type']} | {m['degree']} |" for m in stats["most_connected"]]
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings[:50]]
    return "\n".join(lines) + "\n"


def save_text(path: str | Path, content: str | bytes) -> Path:
    """Write ``content`` to ``path`` (creating folders) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path
