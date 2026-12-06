"""Rule-based (no-LLM) relationship extraction used as the fallback.

Inside each sentence, neighbouring entity mentions are connected when the words
*between* them match a verb pattern (e.g. "works for", "uses", "based in") and
the entity types fit.  Every relationship carries its sentence as evidence, so
nothing is produced that the text does not literally say.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.models import Chunk, Entity, Relationship
from document_processing.text_processing import split_sentence_spans

P, O, L, T, PR, C, D, X = ("Person", "Organization", "Location", "Technology", "Product", "Concept", "Date", "Other")
_ROLES = (r"(?:ceo|cto|cfo|coo|founder|co-founder|director|manager|engineer|scientist|analyst|lecturer|"
          r"professor|head|lead|intern|developer|researcher|architect|president|consultant)")


@dataclass(frozen=True)
class _Pattern:
    relation: str
    regex: re.Pattern
    subjects: frozenset
    objects: frozenset
    reverse: bool = False      # True: the RIGHT mention is the subject ("built by")


def _p(relation, regex, subjects, objects, reverse=False) -> _Pattern:
    return _Pattern(relation, re.compile(regex, re.IGNORECASE), frozenset(subjects), frozenset(objects), reverse)


# Order matters: the first matching pattern whose entity types fit wins.
_PATTERNS = [
    _p("USES", r"\b(?:used|adopted|utili[sz]ed|leveraged)\s+by\b", {P, O, PR, X}, {T}, reverse=True),
    _p("DEVELOPS", r"\b(?:developed|built|created|designed|maintained|released|launched)\b(?:\s+(?:in|on)\b[^,;]{0,25})?\s+by\b", {O, P, X}, {PR, T, X}, reverse=True),
    _p("FOUNDED", r"\b(?:co-)?(?:founded|established|started)\b(?:\s+(?:in|on)\b[^,;]{0,25})?\s+by\b", {P}, {O, PR, X}, reverse=True),
    _p("WORKS_FOR", rf"\bworks?\s+(?:for|at)\b|\bworked\s+(?:for|at)\b|\bworking\s+(?:for|at)\b|\bjoined\b|\bemployed\s+(?:by|at)\b|\b{_ROLES}\s+(?:of|at)\b", {P}, {O, X}),
    _p("FOUNDED", r"\b(?:co-)?founded\b|\bestablished\b", {P}, {O, PR, X}),
    _p("OCCURRED_ON", r"\b(?:founded|established|launched|released|created|incorporated|formed|started|born|joined|began)\s+(?:in|on)\b", {P, O, PR, T}, {D}),
    _p("LOCATED_IN", r"\b(?:based|located|headquartered|situated|lives?|living|born|resides?)\s+(?:in|at)\b|\bbased out of\b|\bmoved to\b|\brelocated to\b", {P, O, PR, X}, {L}),
    _p("PART_OF", r"\b(?:part of|division of|subsidiary of|department of|member of|belongs to|a unit of)\b", {P, O, PR, X}, {O, PR, X}),
    _p("PARTNERS_WITH", r"\b(?:partner(?:ed|s)?\s+with|collaborat(?:es|ed|ing)\s+with|in partnership with|teamed up with)\b", {O, P, X}, {O, P, X}),
    _p("USES", r"\b(?:uses?|used|using|utili[sz]es?|leverages?|adopted|adopts|relies on|built (?:with|on|using)|powered by|developed (?:in|using|with)|written in|runs on|implemented in)\b", {P, O, PR, T, X}, {T}),
    _p("DEVELOPS", r"\b(?:develops?|developed|builds?|built|creates?|created|launche[sd]|launches|released?|maintains?|maintained|produces?|designed|designs)\b", {O, P, X}, {PR, T, X}),
    _p("KNOWS", r"\b(?:knows?|expert in|expertise in|specializes? in|specialises? in|skilled in|proficient in|experienced in|teaches|studies|studied|researche?s|focus(?:es)? on|works? on)\b", {P}, {C, T}),
]
_COORDINATION = re.compile(r"^\s*(?:,|,?\s*and|,?\s*as well as|&|,?\s*or)\s*$", re.IGNORECASE)
_MAX_GAP = 80
_CONJUNCTION_START = re.compile(r"^\s*(?:,\s*)?(?:and|but)\s+", re.IGNORECASE)


@dataclass
class _Mention:
    start: int
    end: int
    entity: Entity


def _find_mentions(sentence: str, entities: list[Entity]) -> list[_Mention]:
    mentions: list[_Mention] = []
    for entity in entities:
        for m in re.finditer(rf"(?<!\w){re.escape(entity.name)}(?!\w)", sentence, re.IGNORECASE):
            mentions.append(_Mention(m.start(), m.end(), entity))
    mentions.sort(key=lambda m: (m.start, -(m.end - m.start)))
    kept: list[_Mention] = []
    for mention in mentions:                      # drop mentions inside longer ones
        if kept and mention.start < kept[-1].end:
            continue
        kept.append(mention)
    return kept


class RuleBasedRelationshipExtractor:
    """Pattern-based relationship extractor; reusable across chunks."""

    def extract(self, chunk: Chunk, entities: list[Entity]) -> list[Relationship]:
        if len(entities) < 2:
            return []
        results: list[Relationship] = []
        seen: set[tuple[str, str, str]] = set()
        for start, end in split_sentence_spans(chunk.text):
            sentence = chunk.text[start:end]
            all_mentions = _find_mentions(sentence, entities)
            no_dates = [m for m in all_mentions if m.entity.entity_type != D]
            candidates = []
            # Date objects are linked on the full list; every other relation skips over dates
            # so that "founded in 2015 by Dr. X" still links the company to X.
            for i in range(len(all_mentions) - 1):
                candidates.extend(r for r in self._pair(sentence, all_mentions, i) if r[1] == "OCCURRED_ON")
            for i in range(len(no_dates) - 1):
                candidates.extend(self._pair(sentence, no_dates, i))
            for subject, relation, obj in candidates:
                key = (subject.name.lower(), relation, obj.name.lower())
                if key in seen or subject.name.lower() == obj.name.lower():
                    continue
                seen.add(key)
                results.append(Relationship(
                    source_entity=subject.name, source_type=subject.entity_type, relation_type=relation,
                    target_entity=obj.name, target_type=obj.entity_type,
                    evidence=" ".join(sentence.split()), source_document=chunk.document,
                    confidence=0.7, page=chunk.page, chunk_id=chunk.chunk_id, method="rules",
                ))
        return results

    @staticmethod
    def _pair(sentence: str, mentions: list[_Mention], i: int):
        """Yield ``(subject, relation, object)`` for mentions[i] and mentions[i+1]."""
        left, right = mentions[i], mentions[i + 1]
        gap = sentence[left.end:right.start]
        if len(gap) > _MAX_GAP:
            return
        for pattern in _PATTERNS:
            if not pattern.regex.search(gap):
                continue
            subject, obj = (right, left) if pattern.reverse else (left, right)
            if obj.entity.entity_type not in pattern.objects:
                continue
            if subject.entity.entity_type not in pattern.subjects:
                # "A works for B and specializes in C": the verb after "and" belongs to A, not B
                if pattern.reverse or not _CONJUNCTION_START.match(gap):
                    continue
                earlier = [m for m in mentions[:i] if m.entity.entity_type in pattern.subjects]
                if not earlier:
                    continue
                subject = earlier[-1]
            subjects, objects = [subject], [obj]
            if pattern.reverse:        # "built by A and B": extend the subject list to the right
                k = i + 1
                while k + 1 < len(mentions) and _COORDINATION.match(sentence[mentions[k].end:mentions[k + 1].start]) \
                        and mentions[k + 1].entity.entity_type in pattern.subjects:
                    subjects.append(mentions[k + 1]); k += 1
            else:                      # "A works for B and C" / "A and B work for C"
                k = i + 1
                while k + 1 < len(mentions):
                    sep = sentence[mentions[k].end:mentions[k + 1].start]
                    nxt = mentions[k + 1].entity
                    if not (_COORDINATION.match(sep) and nxt.entity_type in pattern.objects):
                        break
                    if pattern.relation == "LOCATED_IN" and sep.strip() == "," and nxt.entity_type == L:
                        # "Pune, India": a place hierarchy, not two separate locations
                        yield mentions[k].entity, "LOCATED_IN", nxt
                    else:
                        objects.append(mentions[k + 1])
                    k += 1
                k = i
                while k - 1 >= 0 and _COORDINATION.match(sentence[mentions[k - 1].end:mentions[k].start]) \
                        and mentions[k - 1].entity.entity_type in pattern.subjects:
                    subjects.append(mentions[k - 1]); k -= 1
            for s in subjects:
                for o in objects:
                    yield s.entity, pattern.relation, o.entity
            return
