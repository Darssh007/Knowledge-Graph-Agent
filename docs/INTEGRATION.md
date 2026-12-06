# Integrating L3-09 with L1-07 and L2-11

L3-09 is **independently runnable** and does not import, read or modify any other project (L2-11 is untouched). Integration is done through small, stable interfaces so the three assignments can later be combined into one *AI-Powered Document Intelligence System*.

## The integration point: `service.py`
```python
from config.settings import Settings
from service import KnowledgeGraphService

service = KnowledgeGraphService(Settings.from_env(), mode="auto")   # or "rules" / "llm"
result = service.analyze([("report.pdf", pdf_bytes), ("notes.txt", txt_bytes)])

result.documents        # list[Document]      (name, pages, cleaned text)
result.entities         # list[Entity]        (name, type, source, page, context, confidence)
result.relationships    # list[Relationship]  (source, type, target, evidence, confidence)
result.kg.graph         # networkx.MultiDiGraph
result.to_dict()        # plain JSON-serialisable dict for APIs / other modules
```
Finer-grained pieces can be used on their own: `document_processing.loader.load_document`, `pipeline.ExtractionPipeline`, `graph.knowledge_graph.KnowledgeGraph.build`, `query_engine.engine.QueryEngine`, `exports.exporter`.

## Suggested combined system
```mermaid
flowchart LR
    U[Documents] --> L107["L1-07 (your module: e.g. ingestion / classification)"]
    L107 --> L309["L3-09 Knowledge Graph Agent - KnowledgeGraphService.analyze()"]
    L309 --> KG[("Knowledge graph + entities + relationships")]
    KG --> L211["L2-11 Prompt Evaluation Framework - evaluate the extraction prompts"]
    L211 -. improved prompts .-> L309
```
* **L2-11 ↔ L3-09 (prompt quality):** the two extraction prompts are the constants `SYSTEM_PROMPT` in `entity_extraction/llm_extractor.py` and `relationship_extraction/llm_extractor.py`. L2-11 can evaluate candidate prompts by running `LLMEntityExtractor` / `LLMRelationshipExtractor` with a prompt override on labelled chunks and scoring the output (the validators already give precision-style signals, e.g. how many items were dropped as unsupported).
* **L1-07 → L3-09 (input):** hand over `(filename, bytes)` pairs, or build `core.models.Document` objects directly and call `service.analyze_documents(documents)`.
* **Shared contracts:** `core/models.py` (dataclasses) and `result.to_dict()` (JSON). Keep these stable and the modules stay decoupled.
* **Config:** each module reads its own environment variables; `GROQ_API_KEY` / `GROQ_MODEL` can be shared through one `.env`.
* **Packaging:** to import L3-09 from another project, add its folder to `PYTHONPATH` (or `pip install -e` after adding a `pyproject.toml`), or call `cli.py` as a subprocess and consume the exported JSON/CSV.
