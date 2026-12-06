import csv
import io
import json

import networkx as nx

from core.models import Entity, Relationship
from exports import exporter
from graph.knowledge_graph import KnowledgeGraph

ENTITIES = [
    Entity("Orbit Analytics", "Organization", "a.txt", "A company, with a comma", 0.9, page=2, chunk_id="c1"),
    Entity("Python", "Technology", "a.txt", 'Quote "inside"', None, chunk_id="c1"),
]
RELATIONSHIPS = [Relationship("Orbit Analytics", "Organization", "USES", "Python", "Technology",
                              "Orbit Analytics uses Python.", "a.txt", 0.7, chunk_id="c1")]


def kg():
    return KnowledgeGraph.build(ENTITIES, RELATIONSHIPS)


def test_graphml_is_valid_and_round_trips():
    data = exporter.graphml_bytes(kg())
    assert data.startswith(b"<?xml")
    loaded = nx.read_graphml(io.BytesIO(data))
    assert loaded.number_of_nodes() == 2 and loaded.number_of_edges() == 1
    assert loaded.nodes["organization:orbit analytics"]["entity_type"] == "Organization"
    edge = next(iter(loaded.edges(data=True)))[2]
    assert edge["relation"] == "USES"


def test_json_export_structure():
    data = json.loads(exporter.graph_json(kg()))
    assert data["metadata"]["nodes"] == 2 and data["metadata"]["edges"] == 1
    assert {n["id"] for n in data["nodes"]} == {"organization:orbit analytics", "technology:python"}
    assert data["edges"][0]["source"] == "organization:orbit analytics" and data["edges"][0]["relation"] == "USES"


def test_entities_csv_content_and_escaping():
    rows = list(csv.DictReader(io.StringIO(exporter.entities_csv(ENTITIES))))
    assert list(rows[0]) == exporter.ENTITY_COLUMNS
    assert rows[0]["description"] == "A company, with a comma" and rows[0]["page"] == "2"
    assert rows[1]["description"] == 'Quote "inside"' and rows[1]["confidence"] == ""


def test_relationships_csv_content():
    rows = list(csv.DictReader(io.StringIO(exporter.relationships_csv(RELATIONSHIPS))))
    assert rows[0]["source_entity"] == "Orbit Analytics" and rows[0]["relation_type"] == "USES"
    assert rows[0]["evidence"] == "Orbit Analytics uses Python." and rows[0]["confidence"] == "0.7"


def test_empty_exports_still_have_headers():
    assert exporter.entities_csv([]).strip() == ",".join(exporter.ENTITY_COLUMNS)
    empty = KnowledgeGraph.build([], [])
    assert json.loads(exporter.graph_json(empty))["nodes"] == []
    assert nx.read_graphml(io.BytesIO(exporter.graphml_bytes(empty))).number_of_nodes() == 0


def test_unicode_survives_export():
    k = KnowledgeGraph.build([Entity("Zoë Müller", "Person", "ü.txt")], [])
    assert "Zoë Müller" in exporter.graph_json(k)
    assert nx.read_graphml(io.BytesIO(exporter.graphml_bytes(k))).nodes["person:zoë müller"]["label"] == "Zoë Müller"


def test_report_and_save(tmp_path):
    report = exporter.build_report_markdown(kg(), [], ENTITIES, RELATIONSHIPS, ["a warning"])
    assert "Graph nodes: 2" in report and "a warning" in report and "Orbit Analytics" in report
    path = exporter.save_text(tmp_path / "deep" / "r.md", report)
    assert path.read_text(encoding="utf-8") == report
