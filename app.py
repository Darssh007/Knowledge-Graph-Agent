"""L3-09 Knowledge Graph Agent - Streamlit dashboard.

Run with:  streamlit run app.py
The app launches without an API key; only live (Groq) extraction needs one.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import EXTRACTION_MODES, PROJECT_ROOT, SUPPORTED_EXTENSIONS, Settings
from document_processing.errors import DocumentError
from document_processing.loader import load_document, load_path
from document_processing.text_processing import chunk_document
from exports import exporter
from graph.analysis import graph_statistics
from graph.knowledge_graph import KnowledgeGraph
from llm.errors import LLMError
from llm.groq_client import GroqClient
from pipeline import ExtractionPipeline
from query_engine.engine import QueryEngine
from visualization.pyvis_renderer import ENTITY_STYLES, render_graph_html

SAMPLE_DIR = PROJECT_ROOT / "sample_data"
PAGES = [
    "Home Dashboard", "Document Upload", "Extracted Text", "Entity Extraction",
    "Relationship Extraction", "Knowledge Graph", "Graph Explorer",
    "Search and Query", "Export and Reports", "Settings",
]
MODE_LABELS = {
    "auto": "Auto - Groq when available, rule-based fallback",
    "rules": "Rule-based only (offline, no API key)",
    "llm": "Groq only (no fallback)",
}

st.set_page_config(page_title="L3-09 Knowledge Graph Agent", page_icon="🕸️", layout="wide")


# ----------------------------------------------------------------------------- state
def init_state() -> None:
    defaults = {
        "settings": Settings.from_env(), "mode": "auto", "documents": [], "failed": [],
        "chunks": [], "entities": [], "relationships": [], "kg": None,
        "warnings": [], "entity_summary": {}, "relation_summary": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_results(from_stage: str) -> None:
    """Clear results that depend on something that just changed."""
    if from_stage == "documents":
        st.session_state.update(chunks=[], entities=[], relationships=[], entity_summary={})
    if from_stage in ("documents", "entities"):
        st.session_state.update(relationships=[], relation_summary={})
    st.session_state.kg = None
    st.session_state.warnings = []


def add_documents(files: list[tuple[str, bytes]]) -> None:
    """Load files, keeping good ones and listing bad ones with a reason."""
    settings = st.session_state.settings
    existing = {d.name for d in st.session_state.documents}
    for name, data in files:
        if name in existing:
            st.session_state.failed.append((name, f"'{name}' is already loaded."))
            continue
        try:
            st.session_state.documents.append(load_document(name, data, settings.max_file_size_mb))
            existing.add(name)
        except DocumentError as exc:
            st.session_state.failed.append((name, str(exc)))
    reset_results("documents")


def load_samples() -> None:
    settings = st.session_state.settings
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and path.name not in {d.name for d in st.session_state.documents}:
            try:
                st.session_state.documents.append(load_path(path, settings.max_file_size_mb))
            except DocumentError as exc:
                st.session_state.failed.append((path.name, str(exc)))
    reset_results("documents")


def make_pipeline() -> ExtractionPipeline:
    return ExtractionPipeline(st.session_state.settings, st.session_state.mode)


def all_chunks():
    size = st.session_state.settings.chunk_size
    return [c for d in st.session_state.documents for c in chunk_document(d, size)]


def run_entity_stage() -> bool:
    chunks = all_chunks()
    bar = st.progress(0.0, text="Extracting entities...")
    try:
        result = make_pipeline().extract_entities(chunks, lambda i, n: bar.progress(i / n))
    except LLMError as exc:
        bar.empty()
        st.error(f"Live extraction failed: {exc}")
        return False
    bar.empty()
    reset_results("entities")
    st.session_state.update(chunks=chunks, entities=result.items,
                            entity_summary=result.method_counts, warnings=result.warnings)
    return True


def run_relationship_stage() -> bool:
    bar = st.progress(0.0, text="Extracting relationships...")
    try:
        result = make_pipeline().extract_relationships(
            st.session_state.chunks, st.session_state.entities, lambda i, n: bar.progress(i / n))
    except LLMError as exc:
        bar.empty()
        st.error(f"Live extraction failed: {exc}")
        return False
    bar.empty()
    st.session_state.update(relationships=result.items, relation_summary=result.method_counts)
    st.session_state.warnings = st.session_state.warnings + result.warnings
    st.session_state.kg = None
    return True


def build_graph() -> None:
    st.session_state.kg = KnowledgeGraph.build(st.session_state.entities, st.session_state.relationships)


# --------------------------------------------------------------------------- helpers
def entities_df(entities) -> pd.DataFrame:
    return pd.DataFrame([e.to_dict() for e in entities], columns=exporter.ENTITY_COLUMNS)


def relationships_df(relationships) -> pd.DataFrame:
    return pd.DataFrame([r.to_dict() for r in relationships], columns=exporter.RELATIONSHIP_COLUMNS)


def show_warnings() -> None:
    warnings = st.session_state.warnings
    if warnings:
        with st.expander(f"Notes and warnings ({len(warnings)})"):
            for item in warnings[:100]:
                st.write(f"- {item}")


def show_html(html: str, height: int) -> None:
    """Embed generated HTML (st.iframe on current Streamlit, components.html on older ones)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # pragma: no cover - older Streamlit versions
        import streamlit.components.v1 as components
        components.html(html, height=height, scrolling=False)


def need(condition: bool, message: str) -> bool:
    if not condition:
        st.info(message)
    return condition


def legend() -> None:
    cells = "".join(
        f"<span style='display:inline-block;margin-right:14px'><span style='color:{s['color']};font-size:18px'>&#9679;</span> {t}</span>"
        for t, s in ENTITY_STYLES.items())
    st.markdown(cells, unsafe_allow_html=True)


def method_caption(summary: dict) -> None:
    if summary:
        parts = {"llm": "Groq", "rules": "rule-based", "skipped": "skipped"}
        text = ", ".join(f"{n} chunk(s) by {parts.get(k, k)}" for k, n in summary.items())
        st.caption(f"Extraction method: {text}")


def mode_banner() -> None:
    settings, mode = st.session_state.settings, st.session_state.mode
    if mode == "rules":
        st.info("Mode: rule-based extraction (offline). No API key needed.")
    elif settings.has_api_key:
        st.success(f"Groq key found - live extraction uses model `{settings.groq_model}`.")
    elif mode == "llm":
        st.error("Mode 'Groq only' needs GROQ_API_KEY in your .env file (see Settings).")
    else:
        st.warning("No GROQ_API_KEY set - extraction will use the rule-based fallback. "
                   "Add the key to your .env file for live LLM extraction (see Settings).")


# ------------------------------------------------------------------------------ pages
def page_home() -> None:
    st.title("🕸️ Knowledge Graph Agent")
    st.caption("Document Upload → Text Extraction → Entity Extraction → Relationship Extraction → "
               "Knowledge Graph → Visualization → Query and Analysis")
    s = st.session_state
    kg = s.kg
    types = {e.entity_type for e in s.entities}
    cols = st.columns(6)
    metrics = [("Documents", len(s.documents)), ("Entities", len(s.entities)),
               ("Relationships", len(s.relationships)), ("Entity types", len(types)),
               ("Graph nodes", kg.node_count if kg else 0), ("Graph edges", kg.edge_count if kg else 0)]
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)
    mode_banner()
    st.subheader("Progress")
    steps = [("Documents loaded", bool(s.documents)), ("Entities extracted", bool(s.entities)),
             ("Relationships extracted", bool(s.relationships)), ("Knowledge graph built", kg is not None)]
    for label, done in steps:
        st.write(("✅ " if done else "⬜ ") + label)
    left, right = st.columns(2)
    if left.button("Load sample documents"):
        load_samples()
        st.rerun()
    if right.button("Run full pipeline", type="primary", disabled=not s.documents):
        with st.spinner("Running the full pipeline..."):
            if run_entity_stage() and run_relationship_stage():
                build_graph()
        st.rerun()
    if not s.documents:
        st.info("Start with **Document Upload** (or click *Load sample documents*).")
    show_warnings()


def page_upload() -> None:
    st.header("Document Upload")
    settings = st.session_state.settings
    st.write(f"Supported: PDF, DOCX, TXT. Maximum {settings.max_file_size_mb} MB per file. Several files are allowed.")
    uploads = st.file_uploader("Choose documents", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
                               accept_multiple_files=True)
    c1, c2, c3 = st.columns(3)
    if c1.button("Process uploaded files", type="primary", disabled=not uploads):
        add_documents([(u.name, u.getvalue()) for u in uploads])
    if c2.button("Load sample documents"):
        load_samples()
    if c3.button("Remove all documents"):
        st.session_state.update(documents=[], failed=[])
        reset_results("documents")
        st.rerun()
    for name, error in st.session_state.failed:
        st.error(error)
    docs = st.session_state.documents
    if docs:
        st.subheader("Loaded documents")
        st.dataframe(pd.DataFrame([{
            "Document": d.name, "Type": d.file_type.upper(), "Size (KB)": round(d.size_bytes / 1024, 1),
            "Pages": str(d.page_count) if d.paginated else "-", "Characters": d.char_count,
            "Notes": "; ".join(d.warnings) or "OK"} for d in docs]), width="stretch", hide_index=True)
    else:
        st.info("No documents loaded yet.")


def page_text() -> None:
    st.header("Extracted Text")
    docs = st.session_state.documents
    if not need(bool(docs), "Load documents first (Document Upload)."):
        return
    doc = next(d for d in docs if d.name == st.selectbox("Document", [d.name for d in docs]))
    c = st.columns(3)
    c[0].metric("Pages", doc.page_count if doc.paginated else 1)
    c[1].metric("Characters", doc.char_count)
    c[2].metric("Chunks", len(chunk_document(doc, st.session_state.settings.chunk_size)))
    for note in doc.warnings:
        st.warning(note)
    page_no = 1
    if doc.paginated and doc.page_count > 1:
        page_no = st.number_input("Page", 1, doc.page_count, 1)
    st.text_area("Cleaned text", doc.pages[int(page_no) - 1].text, height=320, disabled=True)
    with st.expander("Chunks used for extraction"):
        chunks = chunk_document(doc, st.session_state.settings.chunk_size)
        st.dataframe(pd.DataFrame([{"Chunk": c.chunk_id, "Page": c.page or "-", "Characters": len(c.text),
                                    "Preview": c.text[:120]} for c in chunks]), width="stretch", hide_index=True)


def page_entities() -> None:
    st.header("Entity Extraction")
    s = st.session_state
    mode_banner()
    if not need(bool(s.documents), "Load documents first (Document Upload)."):
        return
    if st.button("Run entity extraction", type="primary"):
        if run_entity_stage():
            st.success(f"Found {len(s.entities)} entity mention(s).")
    if not s.entities:
        return
    method_caption(s.entity_summary)
    df = entities_df(s.entities)
    c1, c2 = st.columns([2, 1])
    types = c1.multiselect("Entity types", sorted(df.entity_type.unique()), default=sorted(df.entity_type.unique()))
    text = c2.text_input("Search name")
    view = df[df.entity_type.isin(types)]
    if text:
        view = view[view.name.str.contains(text, case=False, regex=False)]
    st.dataframe(view, width="stretch", hide_index=True)
    st.bar_chart(df.entity_type.value_counts())
    show_warnings()


def page_relationships() -> None:
    st.header("Relationship Extraction")
    s = st.session_state
    mode_banner()
    if not need(bool(s.entities), "Run entity extraction first."):
        return
    if st.button("Run relationship extraction", type="primary"):
        if run_relationship_stage():
            st.success(f"Found {len(s.relationships)} relationship mention(s).")
    if not s.relationships:
        if s.relation_summary:
            st.info("No relationships were found in the text.")
        return
    method_caption(s.relation_summary)
    df = relationships_df(s.relationships)
    chosen = st.multiselect("Relationship types", sorted(df.relation_type.unique()), default=sorted(df.relation_type.unique()))
    st.dataframe(df[df.relation_type.isin(chosen)], width="stretch", hide_index=True)
    st.bar_chart(df.relation_type.value_counts())
    show_warnings()


def page_graph() -> None:
    st.header("Knowledge Graph")
    s = st.session_state
    if not need(bool(s.entities), "Extract entities (and relationships) first."):
        return
    if st.button("Build / rebuild knowledge graph", type="primary"):
        build_graph()
    kg = s.kg
    if not need(kg is not None, "Click *Build knowledge graph*."):
        return
    r = kg.report
    st.caption(f"{r.entity_mentions} entity mentions → {r.nodes} nodes "
               f"({r.merged_mentions} duplicates merged); {r.relationship_mentions} relationship mentions → "
               f"{r.edges} edges ({r.merged_relationships} merged, {r.skipped_relationships} skipped).")
    present = sorted({d["entity_type"] for _, d in kg.graph.nodes(data=True)})
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    types = c1.multiselect("Show entity types", present, default=present)
    labels = c2.checkbox("Edge labels", True)
    physics = c3.checkbox("Physics", True)
    height = c4.slider("Height", 400, 900, 650, 50)
    legend()
    if not types:
        st.info("Select at least one entity type.")
        return
    show_html(render_graph_html(kg, entity_types=types, height=height, show_edge_labels=labels, physics=physics),
              height + 30)
    st.caption("Drag to pan, scroll or use the buttons to zoom, click a node or edge to see its details.")


def entity_picker(kg: KnowledgeGraph, key: str, label: str = "Entity") -> str:
    g = kg.graph
    ids = sorted(g.nodes, key=lambda n: g.nodes[n]["label"].lower())
    return st.selectbox(label, ids, key=key, format_func=lambda n: f"{g.nodes[n]['label']}  ({g.nodes[n]['entity_type']})")


def show_profile(engine: QueryEngine, node_id: str) -> None:
    p = engine.profile(node_id)
    st.subheader(f"{p['name']}  ·  {p['type']}")
    c = st.columns(3)
    c[0].metric("Connections (degree)", p["degree"])
    c[1].metric("Outgoing", p["out_degree"])
    c[2].metric("Incoming", p["in_degree"])
    if p["description"]:
        st.write(p["description"])
    if p["aliases"]:
        st.caption("Also written as: " + ", ".join(p["aliases"]))
    st.caption("Found in: " + (", ".join(p["sources"]) or "-"))
    if p["connections"]:
        st.dataframe(pd.DataFrame([{
            "Direction": c["direction"], "Relationship": c["relation"], "Connected entity": c["other_name"],
            "Type": c["other_type"], "Evidence": c["evidence"]} for c in p["connections"]]),
            width="stretch", hide_index=True)
    else:
        st.info("This entity has no relationships.")


def page_explorer() -> None:
    st.header("Graph Explorer")
    kg = st.session_state.kg
    if not need(kg is not None and kg.node_count > 0, "Build the knowledge graph first."):
        return
    engine = QueryEngine(kg)
    node_id = entity_picker(kg, "explorer_node", "Focus entity")
    radius = st.slider("Neighbourhood radius (hops)", 1, 3, 1)
    show_profile(engine, node_id)
    st.subheader("Neighbourhood")
    legend()
    show_html(render_graph_html(kg, node_ids=engine.ego_nodes(node_id, radius), height=520, highlight=node_id), 550)
    st.subheader("Shortest path between two entities")
    c1, c2 = st.columns(2)
    a, b = entity_picker(kg, "path_a", "From"), entity_picker(kg, "path_b", "To")
    if st.button("Find path"):
        hops = engine.shortest_path(a, b) if a != b else []
        if hops is None:
            st.warning("These entities are not connected.")
        elif not hops:
            st.info("Choose two different entities.")
        else:
            for h in hops:
                st.write(f"**{h['from']}** {h['arrow']} *{h['relation']}* {h['arrow']} **{h['to']}**")


def page_search() -> None:
    st.header("Search and Query")
    kg = st.session_state.kg
    if not need(kg is not None and kg.node_count > 0, "Build the knowledge graph first."):
        return
    engine = QueryEngine(kg)
    present = sorted({d["entity_type"] for _, d in kg.graph.nodes(data=True)})
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Search entity by name")
    types = c2.multiselect("Types", present, default=present)
    if query:
        hits = engine.search(query, types)
        if hits:
            st.dataframe(pd.DataFrame(hits).drop(columns=["id"]), width="stretch", hide_index=True)
            chosen = st.selectbox("Show details for", [h["id"] for h in hits],
                                  format_func=lambda i: next(f"{h['name']} ({h['type']})" for h in hits if h["id"] == i))
            show_profile(engine, chosen)
            st.write("**Connected entities:** " + (", ".join(n["name"] for n in engine.neighbors(chosen)) or "none"))
        else:
            st.warning("No matching entity.")
    st.subheader("Graph statistics")
    stats = graph_statistics(kg, top_n=10)
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Nodes", "nodes"), ("Edges", "edges"), ("Density", "density"),
                                        ("Avg degree", "average_degree"), ("Components", "connected_components")]):
        col.metric(label, stats[key])
    a, b = st.columns(2)
    a.write("**Most connected entities**")
    a.dataframe(pd.DataFrame(stats["most_connected"]).drop(columns=["id"]), hide_index=True, width="stretch")
    b.write("**Relationship types**")
    if stats["relation_type_counts"]:
        b.bar_chart(pd.Series(stats["relation_type_counts"]))


def page_export() -> None:
    st.header("Export and Reports")
    s = st.session_state
    if not need(s.kg is not None, "Build the knowledge graph first."):
        return
    kg = s.kg
    c = st.columns(2)
    c[0].download_button("Graph as GraphML", exporter.graphml_bytes(kg), "knowledge_graph.graphml", "application/xml")
    c[1].download_button("Graph as JSON", exporter.graph_json(kg), "knowledge_graph.json", "application/json")
    c[0].download_button("Entities as CSV", exporter.entities_csv(s.entities), "entities.csv", "text/csv")
    c[1].download_button("Relationships as CSV", exporter.relationships_csv(s.relationships), "relationships.csv", "text/csv")
    report = exporter.build_report_markdown(kg, s.documents, s.entities, s.relationships, s.warnings)
    st.download_button("Summary report (Markdown)", report, "knowledge_graph_report.md", "text/markdown")
    if st.button("Save everything to the reports/ folder"):
        out = PROJECT_ROOT / "reports" / "latest_run"
        exporter.save_text(out / "knowledge_graph.graphml", exporter.graphml_bytes(kg))
        exporter.save_text(out / "knowledge_graph.json", exporter.graph_json(kg))
        exporter.save_text(out / "entities.csv", exporter.entities_csv(s.entities))
        exporter.save_text(out / "relationships.csv", exporter.relationships_csv(s.relationships))
        exporter.save_text(out / "report.md", report)
        st.success(f"Saved to {out}")
    with st.expander("Report preview"):
        st.markdown(report)


def page_settings() -> None:
    st.header("Settings")
    s = st.session_state
    settings: Settings = s.settings
    st.subheader("Groq configuration")
    st.write(f"API key: **{settings.api_key_status}**")
    st.write(f"Model: `{settings.groq_model}`")
    st.markdown("The key is read **only** from the `GROQ_API_KEY` environment variable. Put it in a `.env` file "
                "next to `app.py` and restart the app:")
    st.code("GROQ_API_KEY=your_key_here\nGROQ_MODEL=openai/gpt-oss-120b", language="text")
    st.caption("Live extraction needs the key; everything else (upload, rule-based extraction, graph, exports) works without it.")
    st.subheader("Session options")
    s.mode = st.selectbox("Extraction mode", EXTRACTION_MODES, index=EXTRACTION_MODES.index(s.mode),
                          format_func=MODE_LABELS.get)
    c1, c2, c3 = st.columns(3)
    model = c1.text_input("Model (this session only)", settings.groq_model)
    chunk = c2.number_input("Chunk size (characters)", 300, 20000, settings.chunk_size, 100)
    max_mb = c3.number_input("Max file size (MB)", 1, 100, settings.max_file_size_mb)
    if st.button("Apply"):
        s.settings = dataclasses.replace(settings, groq_model=model.strip() or settings.groq_model,
                                         chunk_size=int(chunk), max_file_size_mb=int(max_mb))
        st.success("Settings applied. Re-run extraction to use the new values.")
    st.subheader("Test the connection")
    if st.button("Test Groq connection", disabled=not settings.has_api_key):
        try:
            GroqClient.from_settings(settings).complete_json('Reply with the JSON object {"ok": true}.', "ping")
            st.success("Groq answered correctly.")
        except LLMError as exc:
            st.error(str(exc))
    if not settings.has_api_key:
        st.caption("Set GROQ_API_KEY to enable the connection test.")


PAGE_FUNCTIONS = {
    "Home Dashboard": page_home, "Document Upload": page_upload, "Extracted Text": page_text,
    "Entity Extraction": page_entities, "Relationship Extraction": page_relationships,
    "Knowledge Graph": page_graph, "Graph Explorer": page_explorer, "Search and Query": page_search,
    "Export and Reports": page_export, "Settings": page_settings,
}


def main() -> None:
    init_state()
    st.sidebar.title("L3-09 Knowledge Graph Agent")
    page = st.sidebar.radio("Navigate", PAGES, key="page")
    st.sidebar.divider()
    st.sidebar.caption(f"Documents: {len(st.session_state.documents)} · Mode: {st.session_state.mode}")
    PAGE_FUNCTIONS[page]()


main()
