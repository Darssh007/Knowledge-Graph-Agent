"""Interactive graph rendering with PyVis (vis-network).

The result is ONE self-contained HTML string (the JavaScript libraries are
inlined), so it works offline inside ``streamlit.components.html``.
"""
from __future__ import annotations

import json
from typing import Iterable

from pyvis.network import Network

from graph.knowledge_graph import KnowledgeGraph

# colour + shape per entity type (also used for the legend in the app)
ENTITY_STYLES = {
    "Person":       {"color": "#e4572e", "shape": "dot"},
    "Organization": {"color": "#2e86de", "shape": "square"},
    "Location":     {"color": "#27ae60", "shape": "triangle"},
    "Technology":   {"color": "#8e44ad", "shape": "diamond"},
    "Product":      {"color": "#f39c12", "shape": "hexagon"},
    "Concept":      {"color": "#16a085", "shape": "ellipse"},
    "Date":         {"color": "#7f8c8d", "shape": "star"},
    "Other":        {"color": "#95a5a6", "shape": "dot"},
}

_OPTIONS = {
    "nodes": {"font": {"size": 14, "face": "Arial"}, "borderWidth": 2},
    "edges": {"font": {"size": 11, "align": "middle", "strokeWidth": 3, "strokeColor": "#ffffff"},
              "arrows": {"to": {"enabled": True, "scaleFactor": 0.6}},
              "smooth": {"type": "dynamic"}, "color": {"inherit": False, "color": "#9aa5b1"}},
    "interaction": {"hover": True, "navigationButtons": True, "zoomView": True, "dragView": True,
                    "keyboard": True, "tooltipDelay": 120},
    "physics": {"barnesHut": {"gravitationalConstant": -9000, "springLength": 160, "springConstant": 0.03},
                "stabilization": {"iterations": 200}},
}

# Shows details of the clicked node/edge.  Uses textContent only (never innerHTML),
# because entity names come from uploaded documents and must not run as HTML.
_DETAIL_PANEL = """
<div id="kg-detail" style="position:absolute;top:8px;left:8px;z-index:10;max-width:320px;max-height:60%;
  overflow:auto;background:rgba(255,255,255,.96);border:1px solid #cbd5e1;border-radius:8px;
  padding:10px 12px;font:13px Arial,sans-serif;color:#1f2933;display:none"></div>
<script>
(function () {
  var panel = document.getElementById('kg-detail');
  function line(label, value) {
    if (!value) { return; }
    var p = document.createElement('div');
    var b = document.createElement('b'); b.textContent = label + ': ';
    p.appendChild(b); p.appendChild(document.createTextNode(value));
    panel.appendChild(p);
  }
  function show(rows) {
    panel.replaceChildren();
    rows.forEach(function (r) { line(r[0], r[1]); });
    panel.style.display = 'block';
  }
  network.on('click', function (params) {
    if (params.nodes.length) {
      var d = nodes.get(params.nodes[0]).details || {};
      show([['Entity', d.name], ['Type', d.type], ['Connections', String(d.degree)],
            ['Aliases', d.aliases], ['Sources', d.sources], ['Description', d.description]]);
    } else if (params.edges.length) {
      var e = edges.get(params.edges[0]).details || {};
      show([['Relationship', e.relation], ['From', e.source], ['To', e.target],
            ['Confidence', e.confidence], ['Evidence', e.evidence]]);
    } else { panel.style.display = 'none'; }
  });
})();
</script>
"""


def _safe(value) -> str:
    """Make text safe to embed in the page's inline <script> data.

    Entity names come from uploaded documents.  A name such as ``</script><script>...``
    could otherwise end the data block early and run as code.  Angle brackets are
    replaced by the look-alike characters U+2039 / U+203A, so nothing can form a tag.
    """
    return str(value).replace("<", "\u2039").replace(">", "\u203a")


def render_graph_html(
    kg: KnowledgeGraph,
    entity_types: Iterable[str] | None = None,
    node_ids: Iterable[str] | None = None,
    height: int = 650,
    show_edge_labels: bool = True,
    physics: bool = True,
    highlight: str | None = None,
) -> str:
    """Render the (optionally filtered) graph as interactive HTML.

    ``entity_types`` keeps only those node types; ``node_ids`` keeps only those
    nodes (used for neighbourhood views); ``highlight`` enlarges one node.
    """
    graph = kg.graph
    keep = set(graph.nodes)
    if entity_types is not None:
        keep &= {n for n, d in graph.nodes(data=True) if d["entity_type"] in set(entity_types)}
    if node_ids is not None:
        keep &= set(node_ids)

    net = Network(height=f"{height}px", width="100%", directed=True, bgcolor="#ffffff",
                  font_color="#1f2933", cdn_resources="in_line", notebook=False)
    options = json.loads(json.dumps(_OPTIONS))
    options["physics"]["enabled"] = physics
    net.set_options(json.dumps(options))

    for node_id in keep:
        data = graph.nodes[node_id]
        style = ENTITY_STYLES.get(data["entity_type"], ENTITY_STYLES["Other"])
        degree = graph.degree(node_id)
        details = {
            "name": _safe(data["label"]), "type": data["entity_type"], "degree": degree,
            "aliases": _safe(data.get("aliases", "")), "sources": _safe(data.get("sources", "")),
            "description": _safe(data.get("description", "")),
        }
        net.add_node(
            _safe(node_id), label=_safe(data["label"]), shape=style["shape"], color=style["color"],
            size=14 + min(degree, 12) * 3 + (14 if node_id == highlight else 0),
            borderWidth=4 if node_id == highlight else 2,
            title=_safe(f"{data['label']} ({data['entity_type']})\nConnections: {degree}"),
            details=details,
        )
    for source, target, data in graph.edges(data=True):
        if source in keep and target in keep:
            net.add_edge(
                _safe(source), _safe(target), label=_safe(data["relation"]) if show_edge_labels else "",
                title=_safe(f"{data['relation']}\n{data.get('evidence', '')}"),
                width=1 + min(data.get("weight", 1) - 1, 3),
                details={
                    "relation": _safe(data["relation"]), "source": _safe(graph.nodes[source]["label"]),
                    "target": _safe(graph.nodes[target]["label"]), "evidence": _safe(data.get("evidence", "")),
                    "confidence": "" if data.get("confidence") is None else str(data["confidence"]),
                },
            )
    html = net.generate_html(notebook=False)
    return html.replace("</body>", _DETAIL_PANEL + "</body>") if "</body>" in html else html + _DETAIL_PANEL
