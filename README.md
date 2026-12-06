# L3-09 – Knowledge Graph Agent

An AI-powered agent that reads documents (PDF, DOCX, TXT), extracts **entities** and **relationships**, builds a **knowledge graph** with NetworkX, shows it as an **interactive graph** (PyVis) in a Streamlit dashboard, and lets you **search, analyse and export** it.

> **About the assignment PDF.** No official assignment PDF was provided when this project was generated, so it was built to the scope in the project brief. If you have the PDF, compare its terminology and deliverables with this README (section 18 lists exactly what was implemented) before submitting.

---

## 1. Problem statement
Important facts are buried in long documents. Reading ten reports to answer "who works where, which company uses which technology, what depends on what?" is slow. A **knowledge graph** stores those facts as *nodes* (entities) and *edges* (relationships), so they can be searched, visualised and combined across documents.

## 2. Objectives
1. Accept several PDF / DOCX / TXT files safely (type, size, corrupted-file checks).
2. Extract entities (Person, Organization, Location, Technology, Product, Concept, Date, Other) with source, context and confidence.
3. Extract **only evidence-backed** relationships (WORKS_FOR, LOCATED_IN, USES, DEVELOPS, KNOWS, FOUNDED, PART_OF, PARTNERS_WITH, OCCURRED_ON, RELATED_TO).
4. Merge duplicates across documents into one graph (NetworkX).
5. Visualise, search, query and export the result.
6. Work with an LLM (Groq) **and** without one (rule-based fallback).
7. Stay modular so it can later join L1-07 and L2-11 in one *AI-Powered Document Intelligence System*.

## 3. Features
| Area | What it does |
|---|---|
| Upload | PDF/DOCX/TXT, many files, type + size validation, clear errors for empty/corrupted/scanned/password-protected files |
| Text processing | Unicode clean-up, hyphen/line-wrap repair, whitespace collapse, sentence-aware chunking that keeps document + page |
| Entities | Groq LLM (JSON mode) or offline rules; each entity has name, type, source document, page, context, confidence |
| Relationships | Source → type → target + supporting sentence (evidence) + confidence |
| Graph | NetworkX `MultiDiGraph`, careful duplicate merging, edge weights, multi-document |
| Visualisation | PyVis: shape/colour per type, labels on nodes and edges, zoom/pan/buttons, filter by type, click a node/edge for details |
| Query | Search by name (exact/prefix/substring/alias/typo-tolerant), connections, degree, shortest path, neighbourhood view, statistics |
| Export | GraphML, JSON, entities CSV, relationships CSV, Markdown report |
| Safety | API key only from `GROQ_API_KEY`; LLM output validated; hallucinated entities/relations dropped; HTML-injection-safe graph |

## 4. Architecture

```mermaid
flowchart TB
    UI["app.py - Streamlit dashboard (10 pages)"] --> SVC["service.py - KnowledgeGraphService (integration facade)"]
    CLI["cli.py - command line"] --> SVC
    UI --> PIPE
    SVC --> DOC["document_processing/ - loader, cleaner, chunker"]
    SVC --> PIPE["pipeline.py - ExtractionPipeline (mode, fallback, circuit breaker)"]
    PIPE --> ENT["entity_extraction/ - LLM + rule-based + validation"]
    PIPE --> REL["relationship_extraction/ - LLM + rule-based + validation"]
    ENT --> LLM["llm/ - GroqClient (retries, error mapping, JSON parsing)"]
    REL --> LLM
    LLM -->|HTTPS| GROQ[("Groq API")]
    SVC --> GRAPH["graph/ - entity_resolver + KnowledgeGraph (NetworkX) + analysis"]
    GRAPH --> QRY["query_engine/ - search, profile, paths"]
    GRAPH --> VIZ["visualization/ - PyVis renderer"]
    GRAPH --> EXP["exports/ - GraphML, JSON, CSV, report"]
    CFG["config/ - Settings (.env / environment)"] -.-> PIPE
    CFG -.-> LLM
```

## 5. Workflow

```mermaid
flowchart LR
    A[Upload PDF / DOCX / TXT] --> B[Validate and extract text]
    B --> C[Clean text]
    C --> D[Split into chunks with document + page]
    D --> E{Groq available?}
    E -- yes --> F[LLM entity extraction, JSON mode]
    E -- no / failed --> G[Rule-based entity extraction]
    F --> H[Validate: name must occur in the text]
    G --> I[Entities]
    H --> I
    I --> J[Relationship extraction per chunk - LLM or rules]
    J --> K[Validate: both ends known, evidence must occur in the text]
    K --> L[Resolve duplicates and build NetworkX graph]
    L --> M[Interactive graph]
    L --> N[Search / query / statistics]
    L --> O[Export GraphML, JSON, CSV, report]
```

## 6. Technologies
Python 3.10+ · Streamlit (UI) · Groq API via the `groq` SDK (LLM) · NetworkX (graph) · PyVis (visualisation) · pypdf (PDF) · python-docx (DOCX) · pandas (tables) · python-dotenv (config) · pytest, reportlab (tests / samples).

## 7. Folder structure
```
knowledge_graph_agent/
├── app.py                  Streamlit dashboard (10 sections)
├── cli.py                  Command-line runner
├── service.py              One-call facade for other modules (integration point)
├── pipeline.py             Extraction orchestration (LLM -> fallback)
├── requirements.txt  .env.example  .gitignore  pytest.ini  README.md
├── config/                 settings.py - environment / .env handling
├── core/                   models.py (Document, Chunk, Entity, Relationship), vocabulary.py
├── llm/                    groq_client.py, json_utils.py, errors.py
├── document_processing/    loader.py, text_processing.py, errors.py
├── entity_extraction/      llm_extractor.py, rule_based.py, lexicons.py, validation.py
├── relationship_extraction/ llm_extractor.py, rule_based.py, validation.py
├── graph/                  entity_resolver.py, knowledge_graph.py, analysis.py
├── query_engine/           engine.py
├── visualization/          pyvis_renderer.py
├── exports/                exporter.py
├── tests/                  pytest suite (runs without an API key)
├── sample_data/            TXT, DOCX, PDF samples + generate_samples.py
├── reports/example_output/ real output produced from the samples
└── docs/                   INTERVIEW_GUIDE.md, INTEGRATION.md, screenshots/
```

## 8. Installation (Windows PowerShell, beginner friendly)
1. Install **Python 3.10 or newer** from python.org (tick *Add python.exe to PATH*). Check: `python --version`
2. Unzip the project, open **PowerShell**, and go to the folder:
```powershell
cd C:\path\to\knowledge_graph_agent
```
3. Create and activate a virtual environment (an isolated Python for this project):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
   If PowerShell says *running scripts is disabled*, run this once, then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
4. Install the packages:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. `.env` configuration
```powershell
Copy-Item .env.example .env
notepad .env
```
Fill in:
```
GROQ_API_KEY=your_real_key_here
GROQ_MODEL=openai/gpt-oss-120b
```
* Get a key at <https://console.groq.com>. The key is read **only** from the `GROQ_API_KEY` environment variable; it is never hard-coded, printed or saved. `.env` is in `.gitignore` - never commit or share it.
* **The app starts without a key.** Without it, upload, rule-based extraction, graph, search and exports all work; only *live LLM extraction* needs the key (the app tells you when it is missing).
* `GROQ_MODEL` is configurable because Groq retires models (e.g. `llama-3.3-70b-versatile` was retired on 16 Aug 2026). Check <https://console.groq.com/docs/models> for current names.
* Optional: `MAX_FILE_SIZE_MB`, `CHUNK_SIZE`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, `LLM_TEMPERATURE`.

## 10. Run the application
```powershell
streamlit run app.py
```
The browser opens at <http://localhost:8501>. Quick demo: **Home Dashboard → Load sample documents → Run full pipeline**, then open *Knowledge Graph*.

Without Streamlit (command line):
```powershell
python cli.py sample_data\acme_company_profile.txt sample_data\insight_lens_project_report.docx sample_data\knowledge_graph_research_brief.pdf --mode rules --out reports\my_run
```

## 11. Using the dashboard
| Page | What to do |
|---|---|
| Home Dashboard | Six metrics, progress checklist, *Load sample documents*, *Run full pipeline* |
| Document Upload | Drag in PDF/DOCX/TXT files (several allowed) → *Process uploaded files*. Rejected files are listed with the reason |
| Extracted Text | Read the cleaned text per document/page and see the chunks |
| Entity Extraction | *Run entity extraction*; filter by type/name; chart |
| Relationship Extraction | *Run relationship extraction*; each row has the supporting sentence |
| Knowledge Graph | *Build graph*; filter types, toggle labels/physics; zoom/pan; click a node or edge for details |
| Graph Explorer | Pick an entity: degree, connections, N-hop neighbourhood, shortest path between two entities |
| Search and Query | Search by name, see connected entities and relationships, graph statistics |
| Export and Reports | Download GraphML / JSON / CSVs / Markdown report, or save to `reports\latest_run` |
| Settings | Key status, model, extraction mode, chunk size, *Test Groq connection* |

**Extraction modes** (Settings): *Auto* (Groq if a key exists, else rules; a failing chunk falls back to rules), *Rule-based only* (offline), *Groq only* (no fallback; failing chunks are skipped and reported, never faked).

## 12. How extraction works
1. **Chunking** - text is cleaned and cut at paragraph/sentence boundaries (default 3000 characters). Every chunk remembers its document and page.
2. **Entities (LLM)** - one JSON-mode request per chunk with a strict prompt. The answer is parsed and validated: allowed types only, confidence clamped to 0-1, and **an entity is dropped if its name does not literally appear in the chunk**.
3. **Relationships (LLM)** - the prompt contains the chunk *and* its entity list. A relationship is kept only if **both ends are listed entities, the evidence sentence really occurs in the text (whitespace/case-tolerant), and source ≠ target**. This enforces "do not invent relationships".
4. **Fallback (rules)** - entities: dates, small word lists (technologies, places, concepts, well-known organisations) and context rules (company suffixes, "Dr.", job titles, "based in X"). Relationships: inside one sentence, neighbouring entities are linked when the words between them match a verb pattern ("works for", "uses", "based in", "built by" ...) *and* the entity types fit. Confidence values here are fixed heuristic scores, not probabilities.
5. **Resilience** - retries with back-off for rate limits/timeouts/5xx; bad JSON is retried; a wrong API key switches the LLM off for the run; three failures in a row trip a circuit breaker so you are not kept waiting.

## 13. How the knowledge graph is created
* Each distinct entity becomes a **node**; each relationship becomes a directed **edge** whose key is its type.
* **Duplicate handling:** names are normalised (case, titles like *Dr.*, suffixes like *Inc/Ltd/Pvt*, punctuation). Same normalised name + compatible type ⇒ one node ("Dr. Priya Sharma" = "Priya Sharma"). A generic *Other* joins the single concrete type of the same name. Different concrete types stay separate ("Apple" the company vs product). A short company name joins a longer one only if it is a prefix of **exactly one** candidate.
* The same relationship found again increases the edge `weight` and collects up to three evidence sentences and all source documents.
* Node attributes: `label, entity_type, aliases, sources, description, mentions, confidence`.

## 14. Exporting results
*Export and Reports* page (or `cli.py --out`): `knowledge_graph.graphml` (Gephi/yEd/Cytoscape), `knowledge_graph.json`, `entities.csv`, `relationships.csv`, `report.md`.

## 15. Running the tests
```powershell
python -m pytest
```
**151 tests, no API key or internet needed.** They cover PDF/DOCX/TXT extraction, invalid/corrupted files, entity and relationship extraction (rule-based and LLM), JSON validation, duplicate handling, graph construction/statistics/queries, all exports, visualisation (incl. HTML-injection safety), API failures (rate limit, timeout, connection, 5xx, bad key, invalid/empty JSON), the pipeline fallback logic, and a headless run of the whole Streamlit UI. `tests/test_groq_sdk_integration.py` runs the *real* `groq` SDK against a tiny local HTTP server to prove request format, retries and error mapping.

## 16. Sample input and real expected output
`sample_data/acme_company_profile.txt` (excerpt):
```
Orbit Analytics was founded in 2015 by Dr. Priya Sharma, the CEO of the company.
Rahul Verma works for Orbit Analytics and specializes in machine learning.
The engineering team uses Python, PostgreSQL and Docker to build data pipelines.
```
Running the three sample files (TXT + DOCX + PDF) in **rule-based mode** produced exactly this (see `reports/example_output/`):

| Metric | Value |
|---|---|
| Documents / entity mentions / relationship mentions | 3 / 46 / 26 |
| Graph nodes / edges | 33 / 24 |
| Most connected entity | Orbit Analytics (Organization), 8 connections |

Selected relationships (each with its sentence as evidence in `relationships.csv`):
```
Priya Sharma   FOUNDED    Orbit Analytics
Rahul Verma    WORKS_FOR  Orbit Analytics
Rahul Verma    KNOWS      machine learning
Orbit Analytics USES      Apache Spark
Orbit Analytics DEVELOPS  Insight Lens
Pune           LOCATED_IN India
Meera Nair     WORKS_FOR  Riverbend Institute of Technology
```
One node in `knowledge_graph.json` (merged from two documents; note the alias):
```json
{"id": "organization:orbit analytics", "label": "Orbit Analytics", "entity_type": "Organization",
 "aliases": "Orbit Analytics Pvt Ltd", "sources": "acme_company_profile.txt; insight_lens_project_report.docx",
 "mentions": 3, "confidence": 0.75}
```
LLM mode produces the same file formats, typically with richer entities and relationships; results depend on the model.

## 17. Screenshots
Real screenshots of the running app are in `docs/screenshots/`. To capture your own: run the app, load the samples, open each page, then press **Win + Shift + S** (Snipping Tool) and save the image into `docs/screenshots/`.

## 18. Requirement coverage
Implemented: all of sections A-H of the brief (upload, text processing, entities, relationships, graph, visualisation, search/query, export), Groq integration (env-only key, `.env`, JSON output + validation, error/rate-limit/timeout handling, fallback, `GROQ_MODEL`), the 10 dashboard sections with the 6 metrics, the modular structure, pytest tests, this README with diagrams, and the integration notes. See `docs/INTEGRATION.md`.

## 19. Limitations (honest list)
* **Live Groq extraction has not been run against the real Groq service** in this build (no key was available). The request/response path is verified with the real SDK against a local stand-in server; model behaviour with real data is untested. Use *Settings → Test Groq connection* first.
* The **rule-based fallback is heuristic**: it relies on word lists, capitalisation and verb patterns, so it misses relationships phrased unusually (pronouns like "it/they", cross-sentence facts) and can mis-type unknown names. It labels uncertain names *Other*.
* **Scanned PDFs** need OCR (not included). Tables in PDFs are read as plain text.
* English-only rules and prompts.
* Entity merging is deliberately conservative: spelling variants such as "P. Sharma" are not merged.
* Documents are sent to Groq in LLM mode - don't use confidential material unless that is acceptable.
* Results live in the browser session; use the export page to keep them.

## 20. Future enhancements
OCR for scanned PDFs · embeddings-based entity matching · coreference resolution ("she" → Priya) · persistent graph database (Neo4j) · relationship confidence calibration · multi-language support · feedback loop to correct entities · integration with L1-07 and L2-11 (see `docs/INTEGRATION.md`).

## 21. Interview explanation
See **`docs/INTERVIEW_GUIDE.md`** for a plain-language walk-through of every module and likely interview questions.
