"""High-level facade: the single entry point other modules should integrate with.

Example (future L1-07 / L2-11 integration)::

    from service import KnowledgeGraphService
    result = KnowledgeGraphService(mode="auto").analyze([("report.pdf", pdf_bytes)])
    payload = result.to_dict()          # plain JSON-serialisable dict
    graph   = result.kg.graph           # NetworkX MultiDiGraph
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from config.settings import Settings
from core.models import Chunk, Document, Entity, Relationship
from document_processing.errors import DocumentError
from document_processing.loader import load_document
from document_processing.text_processing import chunk_document
from graph.analysis import graph_statistics
from graph.knowledge_graph import KnowledgeGraph
from pipeline import ExtractionPipeline


@dataclass
class AnalysisResult:
    """Everything produced by one run of the agent."""
    documents: list[Document] = field(default_factory=list)
    failed_documents: list[tuple[str, str]] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    kg: KnowledgeGraph = field(default_factory=KnowledgeGraph)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "documents": [{"name": d.name, "type": d.file_type, "pages": d.page_count,
                           "characters": d.char_count} for d in self.documents],
            "failed_documents": [{"name": n, "error": e} for n, e in self.failed_documents],
            "entities": [e.to_dict() for e in self.entities],
            "relationships": [r.to_dict() for r in self.relationships],
            "statistics": graph_statistics(self.kg),
            "warnings": self.warnings,
        }


class KnowledgeGraphService:
    """Upload -> text -> entities -> relationships -> knowledge graph, in one call."""

    def __init__(self, settings: Settings | None = None, mode: str = "auto", llm_client=None) -> None:
        self.settings = settings or Settings.from_env()
        self.mode = mode
        self.llm_client = llm_client

    def load_documents(self, files: Iterable[tuple[str, bytes]]) -> tuple[list[Document], list[tuple[str, str]]]:
        """Load ``(filename, bytes)`` pairs; bad files are reported, never fatal."""
        documents, failures = [], []
        for name, data in files:
            try:
                documents.append(load_document(name, data, self.settings.max_file_size_mb))
            except DocumentError as exc:
                failures.append((name, str(exc)))
        return documents, failures

    def analyze(self, files: Iterable[tuple[str, bytes]]) -> AnalysisResult:
        documents, failures = self.load_documents(files)
        return self.analyze_documents(documents, failures)

    def analyze_documents(self, documents: list[Document], failures=None) -> AnalysisResult:
        result = AnalysisResult(documents=documents, failed_documents=list(failures or []))
        for document in documents:
            result.chunks.extend(chunk_document(document, self.settings.chunk_size))
            result.warnings.extend(f"{document.name}: {w}" for w in document.warnings)
        pipeline = ExtractionPipeline(self.settings, self.mode, self.llm_client)
        entities = pipeline.extract_entities(result.chunks)
        relations = pipeline.extract_relationships(result.chunks, entities.items)
        result.entities, result.relationships = entities.items, relations.items
        result.warnings += entities.warnings + relations.warnings
        result.kg = KnowledgeGraph.build(result.entities, result.relationships)
        return result
