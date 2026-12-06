"""Orchestrates extraction: LLM first, rule-based fallback, validated output."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from config.settings import EXTRACTION_MODES, Settings
from core.models import Chunk, Entity, Relationship
from entity_extraction.llm_extractor import LLMEntityExtractor
from entity_extraction.rule_based import RuleBasedEntityExtractor
from llm.errors import LLMError, LLMUnavailableError
from llm.groq_client import GroqClient
from relationship_extraction.llm_extractor import LLMRelationshipExtractor
from relationship_extraction.rule_based import RuleBasedRelationshipExtractor

ProgressFn = Callable[[int, int], None]


@dataclass
class StageResult:
    """Output of one extraction stage."""
    items: list = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    method_counts: dict[str, int] = field(default_factory=dict)   # chunks handled per method


class ExtractionPipeline:
    """Runs entity and relationship extraction over chunks.

    mode "auto"  - Groq when a key exists; any failing chunk falls back to rules
    mode "rules" - rule-based only (offline, no key needed)
    mode "llm"   - Groq only; failing chunks are skipped and reported
    After ``MAX_CONSECUTIVE_FAILURES`` failures in a row, or any fatal error
    (bad key), the LLM is switched off for the rest of the run so the user is
    not kept waiting on a service that is down.
    """

    MAX_CONSECUTIVE_FAILURES = 3

    def __init__(self, settings: Settings, mode: str = "auto", llm_client=None) -> None:
        if mode not in EXTRACTION_MODES:
            raise ValueError(f"mode must be one of {EXTRACTION_MODES}")
        self.settings = settings
        self.mode = mode
        self._client = llm_client
        self._off_reason: str | None = None
        self._failures = 0
        self._rule_entities = RuleBasedEntityExtractor()
        self._rule_relations = RuleBasedRelationshipExtractor()

    # ----------------------------------------------------------------- LLM state
    def _llm_ready(self) -> bool:
        if self.mode == "rules":
            return False
        if self._off_reason:
            if self.mode == "llm":
                raise LLMUnavailableError(self._off_reason)
            return False
        if self._client is None:
            try:
                self._client = GroqClient.from_settings(self.settings)
            except LLMUnavailableError as exc:
                if self.mode == "llm":
                    raise
                self._off_reason = str(exc)
                return False
        return True

    def _run(self, chunks: list[Chunk], llm_call, rule_call, progress: ProgressFn | None) -> StageResult:
        result = StageResult()
        counts: Counter = Counter()
        for index, chunk in enumerate(chunks, start=1):
            handled = False
            if self._llm_ready():
                try:
                    items, issues = llm_call(chunk)
                    result.items.extend(items)
                    result.warnings.extend(f"[{chunk.chunk_id}] {issue}" for issue in issues)
                    counts["llm"] += 1
                    self._failures = 0
                    handled = True
                except LLMError as exc:
                    self._failures += 1
                    if exc.fatal and self.mode == "llm":
                        raise
                    if exc.fatal or self._failures >= self.MAX_CONSECUTIVE_FAILURES:
                        self._off_reason = f"LLM switched off for this run: {exc}"
                        result.warnings.append(self._off_reason)
                    outcome = "rule-based fallback used" if self.mode == "auto" else "chunk skipped"
                    result.warnings.append(f"[{chunk.chunk_id}] LLM failed ({exc}); {outcome}.")
            if not handled:
                if self.mode == "llm":
                    counts["skipped"] += 1
                else:
                    result.items.extend(rule_call(chunk))
                    counts["rules"] += 1
            if progress:
                progress(index, len(chunks))
        result.method_counts = dict(counts)
        return result

    # ------------------------------------------------------------------- stages
    def extract_entities(self, chunks: list[Chunk], progress: ProgressFn | None = None) -> StageResult:
        llm = None

        def llm_call(chunk):
            nonlocal llm
            llm = llm or LLMEntityExtractor(self._client)
            return llm.extract(chunk)

        result = self._run(chunks, llm_call, self._rule_entities.extract, progress)
        self._note_fallback(result, "entity")
        return result

    def extract_relationships(self, chunks: list[Chunk], entities: list[Entity],
                              progress: ProgressFn | None = None) -> StageResult:
        by_chunk: dict[str, list[Entity]] = {}
        for entity in entities:
            by_chunk.setdefault(entity.chunk_id, []).append(entity)
        llm = None

        def llm_call(chunk):
            nonlocal llm
            llm = llm or LLMRelationshipExtractor(self._client)
            return llm.extract(chunk, by_chunk.get(chunk.chunk_id, []))

        def rule_call(chunk):
            return self._rule_relations.extract(chunk, by_chunk.get(chunk.chunk_id, []))

        result = self._run(chunks, llm_call, rule_call, progress)
        self._note_fallback(result, "relationship")
        return result

    def _note_fallback(self, result: StageResult, label: str) -> None:
        if self.mode == "auto" and self._off_reason and result.method_counts.get("rules"):
            if not any("switched off" in w or "GROQ_API_KEY" in w for w in result.warnings):
                result.warnings.insert(0, f"Rule-based {label} extraction was used: {self._off_reason}")
