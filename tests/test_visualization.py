import re

from core.models import Entity, Relationship
from graph.knowledge_graph import KnowledgeGraph
from visualization import pyvis_renderer
from visualization.pyvis_renderer import ENTITY_STYLES, render_graph_html

ENTITIES = [Entity("Priya Sharma", "Person", "a.txt", "Founder"), Entity("Orbit Analytics", "Organization", "a.txt"),
            Entity("Python", "Technology", "a.txt"), Entity("Pune", "Location", "a.txt")]
RELS = [Relationship("Priya Sharma", "Person", "FOUNDED", "Orbit Analytics", "Organization", "Priya founded Orbit.", "a.txt", 0.8),
        Relationship("Orbit Analytics", "Organization", "USES", "Python", "Technology", "Orbit uses Python.", "a.txt")]


def graph():
    return KnowledgeGraph.build(ENTITIES, RELS)


def test_html_contains_nodes_edges_labels_and_type_styles():
    html = render_graph_html(graph())
    for label in ["Priya Sharma", "Orbit Analytics", "Python", "Pune", "FOUNDED", "USES"]:
        assert label in html
    for style in (ENTITY_STYLES["Person"], ENTITY_STYLES["Organization"], ENTITY_STYLES["Technology"]):
        assert style["color"] in html and f'"shape": "{style["shape"]}"' in html


def test_every_entity_type_has_a_distinct_style():
    colors = {s["color"] for s in ENTITY_STYLES.values()}
    assert len(colors) == len(ENTITY_STYLES)


def test_zoom_pan_and_navigation_controls_enabled():
    html = render_graph_html(graph())
    for option in ('"navigationButtons": true', '"zoomView": true', '"dragView": true'):
        assert option in html


def test_filter_by_entity_type_removes_other_nodes_and_their_edges():
    html = render_graph_html(graph(), entity_types=["Person", "Organization"])
    assert "Priya Sharma" in html and "FOUNDED" in html
    assert '"label": "Python"' not in html and "USES" not in html and '"label": "Pune"' not in html


def test_node_subset_and_edge_label_toggle():
    html = render_graph_html(graph(), node_ids={"organization:orbit analytics", "technology:python"}, show_edge_labels=False)
    assert '"label": "Priya Sharma"' not in html and '"label": "USES"' not in html


def test_detail_panel_is_wired_to_click_events():
    html = render_graph_html(graph())
    assert "network.on('click'" in html and 'id="kg-detail"' in html


def test_detail_panel_script_never_uses_innerhtml():
    assert "innerHTML" not in pyvis_renderer._DETAIL_PANEL
    assert "textContent" in pyvis_renderer._DETAIL_PANEL


def test_malicious_entity_names_cannot_break_out_of_the_script_block():
    evil = "</script><script>alert(1)</script>"
    kg = KnowledgeGraph.build([Entity(evil, "Person", "a.txt", description=evil), Entity("Acme", "Organization", "a.txt")],
                              [Relationship(evil, "Person", "WORKS_FOR", "Acme", "Organization", evil, "a.txt")])
    html = render_graph_html(kg)
    assert evil not in html and "<script>alert(1)" not in html
    assert not re.search(r"<script[^>]*>\s*alert", html)


def test_empty_graph_renders():
    assert "<html" in render_graph_html(KnowledgeGraph.build([], []))
