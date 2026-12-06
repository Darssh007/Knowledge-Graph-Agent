import networkx as nx

from core.models import Entity, Relationship
from graph.analysis import graph_statistics
from graph.entity_resolver import normalize_name, resolve_entities
from graph.knowledge_graph import KnowledgeGraph
from query_engine.engine import QueryEngine


def rel(src, st, kind, tgt, tt, doc="a.txt", evidence="evidence", conf=0.8):
    return Relationship(src, st, kind, tgt, tt, evidence, doc, conf)


# -------------------------------------------------------- duplicate handling
def test_normalisation_ignores_case_titles_punctuation_and_company_suffix():
    assert normalize_name("Dr. Priya  Sharma") == "priya sharma"
    assert normalize_name("Acme Technologies, Inc.") == "acme technologies"
    assert normalize_name("C++") == "c++" and normalize_name("Node.js") == "node.js"


def test_same_entity_in_many_forms_becomes_one_node():
    result = resolve_entities([
        Entity("Priya Sharma", "Person", "a.txt", "short", 0.7),
        Entity("Dr. Priya Sharma", "Person", "b.txt", "longer description here", 0.9),
        Entity("priya sharma", "Person", "b.txt"),
    ])
    assert len(result.nodes) == 1
    node = result.nodes[0]
    assert node.mentions == 3 and node.sources == ["a.txt", "b.txt"]
    assert node.confidence == 0.9 and node.description == "longer description here"
    assert node.label == "Priya Sharma" and "Dr. Priya Sharma" in node.aliases


def test_generic_other_merges_into_the_single_concrete_type():
    result = resolve_entities([Entity("Orbit Analytics", "Organization", "a"), Entity("Orbit Analytics", "Other", "b")])
    assert [n.entity_type for n in result.nodes] == ["Organization"]


def test_different_concrete_types_stay_separate():
    result = resolve_entities([Entity("Apple", "Organization", "a"), Entity("Apple", "Product", "a")])
    assert len(result.nodes) == 2


def test_short_org_name_joins_unique_longer_name_but_not_when_ambiguous():
    merged = resolve_entities([Entity("Acme", "Organization", "a"), Entity("Acme Technologies", "Organization", "a")])
    assert len(merged.nodes) == 1
    ambiguous = resolve_entities([Entity("Acme", "Organization", "a"), Entity("Acme Labs", "Organization", "a"),
                                  Entity("Acme Technologies", "Organization", "a")])
    assert len(ambiguous.nodes) == 3


# ------------------------------------------------------------- construction
def build():
    entities = [
        Entity("Priya Sharma", "Person", "a.txt"), Entity("Dr. Priya Sharma", "Person", "b.txt"),
        Entity("Orbit Analytics", "Organization", "a.txt"), Entity("Python", "Technology", "a.txt"),
        Entity("Pune", "Location", "a.txt"), Entity("Lonely Concept", "Concept", "a.txt"),
    ]
    relationships = [
        rel("Priya Sharma", "Person", "FOUNDED", "Orbit Analytics", "Organization", "a.txt", "e1"),
        rel("Dr. Priya Sharma", "Person", "FOUNDED", "Orbit Analytics", "Organization", "b.txt", "e2"),
        rel("Orbit Analytics", "Organization", "USES", "Python", "Technology"),
        rel("Orbit Analytics", "Organization", "LOCATED_IN", "Pune", "Location"),
        rel("Priya Sharma", "Person", "KNOWS", "Priya Sharma", "Person"),           # self loop
    ]
    return KnowledgeGraph.build(entities, relationships)


def test_graph_nodes_edges_and_attributes():
    kg = build()
    assert isinstance(kg.graph, nx.MultiDiGraph)
    assert kg.node_count == 5 and kg.edge_count == 3
    node = kg.graph.nodes["person:priya sharma"]
    assert node["entity_type"] == "Person" and node["label"] == "Priya Sharma"
    edge = kg.graph["person:priya sharma"]["organization:orbit analytics"]["FOUNDED"]
    assert edge["relation"] == "FOUNDED" and edge["weight"] == 2
    assert edge["sources"] == "a.txt; b.txt" and "e1" in edge["evidence"] and "e2" in edge["evidence"]


def test_build_report_counts():
    r = build().report
    assert (r.entity_mentions, r.nodes, r.merged_mentions) == (6, 5, 1)
    assert (r.relationship_mentions, r.edges, r.merged_relationships, r.skipped_relationships) == (5, 3, 1, 1)


def test_relationship_to_unlisted_entity_creates_its_node():
    kg = KnowledgeGraph.build([Entity("A Corp", "Organization", "a")],
                              [rel("A Corp", "Organization", "USES", "Rust", "Technology")])
    assert kg.node_count == 2 and kg.edge_count == 1


def test_empty_graph_is_valid():
    kg = KnowledgeGraph.build([], [])
    assert kg.node_count == 0 and graph_statistics(kg)["connected_components"] == 0


def test_filter_by_type():
    sub = build().subgraph_by_types(["Person", "Organization"])
    assert set(sub.nodes) == {"person:priya sharma", "organization:orbit analytics"}


# ----------------------------------------------------------- stats and query
def test_statistics():
    stats = graph_statistics(build())
    assert stats["nodes"] == 5 and stats["edges"] == 3
    assert stats["connected_components"] == 2 and stats["isolated_nodes"] == 1
    assert stats["most_connected"][0]["name"] == "Orbit Analytics"
    assert stats["entity_type_counts"]["Person"] == 1


def test_search_ranks_exact_then_prefix_and_supports_aliases_and_typos():
    engine = QueryEngine(build())
    assert engine.search("orbit analytics")[0]["name"] == "Orbit Analytics"
    assert engine.search("orb")[0]["name"] == "Orbit Analytics"
    assert engine.search("Dr. Priya Sharma")[0]["name"] == "Priya Sharma"
    assert engine.search("pythom")[0]["name"] == "Python"
    assert engine.search("zzzz") == [] and engine.search("   ") == []
    assert engine.search("p", entity_types=["Location"])[0]["name"] == "Pune"


def test_profile_shows_degree_and_relationships():
    profile = QueryEngine(build()).profile("organization:orbit analytics")
    assert profile["degree"] == 3 and profile["in_degree"] == 1 and profile["out_degree"] == 2
    relations = {(c["direction"], c["relation"], c["other_name"]) for c in profile["connections"]}
    assert relations == {("incoming", "FOUNDED", "Priya Sharma"), ("outgoing", "USES", "Python"),
                         ("outgoing", "LOCATED_IN", "Pune")}


def test_neighbors_paths_and_ego():
    engine = QueryEngine(build())
    assert [n["name"] for n in engine.neighbors("organization:orbit analytics")] == ["Priya Sharma", "Pune", "Python"]
    hops = engine.shortest_path("person:priya sharma", "technology:python")
    assert [(h["from"], h["relation"], h["to"]) for h in hops] == [
        ("Priya Sharma", "FOUNDED", "Orbit Analytics"), ("Orbit Analytics", "USES", "Python")]
    assert engine.shortest_path("person:priya sharma", "concept:lonely concept") is None
    assert engine.ego_nodes("technology:python", 1) == {"technology:python", "organization:orbit analytics"}


def test_unknown_entity_profile_raises():
    import pytest
    with pytest.raises(KeyError):
        QueryEngine(build()).profile("nope")
