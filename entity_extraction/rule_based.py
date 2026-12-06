"""Rule-based (no-LLM) entity extraction used as the fallback.

It combines dates, small lexicons (technologies, known organisations, places,
concepts) and capitalisation/context rules (company suffixes, titles, job roles,
"based in X" ...).  It is deliberately conservative and offline.  Confidence
values are fixed *heuristic* scores per rule, not statistical probabilities.
"""
from __future__ import annotations

import re

from core.models import Chunk, Entity
from document_processing.text_processing import split_sentence_spans
from entity_extraction import lexicons as lx

_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
           "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec")
_DATE_FULL = re.compile(
    rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?[ \t]+)?(?:{_MONTHS})\.?[ \t]+(?:\d{{1,2}}(?:st|nd|rd|th)?,?[ \t]+)?(?:19|20)\d{{2}}\b"
    r"|\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/(?:19|20)?\d{2}\b")
_DATE_YEAR = re.compile(r"\b(?:in|since|by|during|until|from|of)[ \t]+((?:19|20)\d{2})\b")

_CAP = r"[A-Z][A-Za-z0-9&'’\-]*"
_SEQ = rf"{_CAP}(?:(?:[ \t]+(?:of|for|de))?[ \t]+{_CAP}){{0,5}}"
_SEQ_RE = re.compile(rf"(?P<title>(?:Dr|Prof|Professor|Mr|Mrs|Ms)\b\.?[ \t]+)?(?P<name>{_SEQ})")
_TOKEN_RE = re.compile(_CAP)

_LOC_CUE = re.compile(r"(?:based in|located in|headquartered in|born in|lives in|living in|moved to|relocated to|situated in)\s+$")
_PROD_CUE = re.compile(r"(?:launched|released|introduced|unveiled|announced|called|named|known as|dubbed)\s+(?:the\s+|its\s+|a\s+new\s+|a\s+|an\s+)?$")
_ROLE_BEFORE = re.compile(rf"(?:{lx.ROLE_WORDS})\s*[,:]?\s*$", re.IGNORECASE)
_BY_BEFORE = re.compile(r"\b(?:founded|co-founded|authored|written|led|mentored|supervised|taught)\s+by\s+$")
_ROLE_AFTER = re.compile(rf"^\s*,\s*(?:the\s+|a\s+|an\s+)?(?:[A-Za-z\-]+\s+){{0,3}}?(?:{lx.ROLE_WORDS})\b", re.IGNORECASE)
_VERB_AFTER = re.compile(rf"^\s+(?:{lx.PERSON_VERBS})\b")
_HUMAN_VERB_AFTER = re.compile(
    r"^\s+(?:works|worked|joined|leads|studied|graduated|lives|lived|teaches|taught|manages|presented|"
    r"moved|specializes|specialises|mentors|supervises|serves|heads|said|says|holds|earned)\b")
_ROLE_SET = {"ceo", "cto", "cfo", "coo", "founder", "co-founder", "cofounder", "director", "manager",
             "engineer", "scientist", "analyst", "lecturer", "professor", "head", "lead", "intern",
             "developer", "researcher", "architect", "president", "chairman", "student", "teacher",
             "author", "consultant", "designer", "programmer"}
_NAME_TOKEN = re.compile(r"^[A-Z][a-z]+(?:['’\-][A-Z]?[a-z]+)*$")


def _term_regex(terms, flags=0):
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile(r"(?<![\w.#+\-])(?:%s)(?![\w])" % "|".join(re.escape(t) for t in ordered), flags)


class RuleBasedEntityExtractor:
    """Offline entity extractor; one instance can be reused for every chunk."""

    def __init__(self) -> None:
        self._lexicons = [
            ("Technology", _term_regex(lx.TECHNOLOGIES), 0.85),
            ("Product", _term_regex(lx.PRODUCTS), 0.8),
            ("Organization", _term_regex(lx.ORGANIZATIONS), 0.85),
            ("Location", _term_regex(lx.LOCATIONS), 0.85),
            ("Concept", _term_regex(lx.CONCEPTS, re.IGNORECASE), 0.75),
        ]
        self._lex_lookup: dict[str, str] = {}
        for etype, terms in (("Technology", lx.TECHNOLOGIES), ("Product", lx.PRODUCTS),
                             ("Organization", lx.ORGANIZATIONS), ("Location", lx.LOCATIONS),
                             ("Concept", lx.CONCEPTS)):
            for term in terms:
                self._lex_lookup.setdefault(term.lower(), etype)

    # ------------------------------------------------------------------ helpers
    def _lexicon_hits(self, text: str) -> list[tuple[int, int, str, float]]:
        hits = []
        for etype, regex, conf in self._lexicons:
            hits.extend((m.start(), m.end(), etype, conf) for m in regex.finditer(text))
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        chosen, last_end = [], -1
        for hit in hits:                      # keep the longest, drop overlaps
            if hit[0] >= last_end:
                chosen.append(hit)
                last_end = hit[1]
        return chosen

    @staticmethod
    def _is_heading(text: str, start: int, end: int) -> bool:
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        line_end = len(text) if line_end == -1 else line_end
        line = text[line_start:line_end].strip()
        return bool(line) and len(line) < 80 and line[-1] not in ".!?;,"      # title / heading line

    def _classify(self, text, start, end, tokens, titled, lex_overlap, lex_exact):
        """Return ``(type, confidence)`` for a capitalised sequence, or ``None``."""
        name = text[start:end]
        if name in self._short_orgs:
            return "Organization", 0.7
        if lex_exact:
            return self._lex_lookup[name.lower()], 0.85
        words = name.split()
        if words[-1].rstrip(".") in lx.ORG_SUFFIXES or (len(words) > 1 and any(w in lx.ORG_PREFIXES for w in words)):
            return "Organization", 0.75
        before = text[max(0, start - 50):start]
        after = text[end:end + 60]
        person_tokens = all(_NAME_TOKEN.match(t) and t not in lx.STOP_START for t in words) and len(words) <= 4
        role_before = bool(_ROLE_BEFORE.search(before))
        if person_tokens and (titled or role_before):
            return "Person", 0.8
        if lex_overlap:
            return None
        if _LOC_CUE.search(before):
            return "Location", 0.7
        if person_tokens:
            if len(words) >= 2 and (_ROLE_AFTER.search(after) or _VERB_AFTER.search(after) or _BY_BEFORE.search(before)):
                return "Person", 0.7
            if len(words) == 1 and (_ROLE_AFTER.search(after) or _HUMAN_VERB_AFTER.search(after)):
                return "Person", 0.65
        if _PROD_CUE.search(before):
            return "Product", 0.6
        if 2 <= len(words) <= 4 and not self._is_heading(text, start, end):
            return "Other", 0.4
        return None

    @staticmethod
    def _short_org_forms(text: str) -> set[str]:
        """Short forms of company names that carry a suffix, e.g. "Orbit Analytics" for "... Pvt Ltd"."""
        forms: set[str] = set()
        for m in _SEQ_RE.finditer(text):
            words = m.group("name").split()
            while len(words) > 1 and words[-1].rstrip(".") in lx.ORG_SUFFIXES:
                words = words[:-1]
                forms.add(" ".join(words))
        return forms

    # --------------------------------------------------------------- public API
    def extract(self, chunk: Chunk) -> list[Entity]:
        text = chunk.text
        taken: list[tuple[int, int]] = []
        found: list[tuple[int, int, str, str, float]] = []   # start, end, name, type, conf

        def free(s: int, e: int) -> bool:
            return all(e <= ts or s >= te for ts, te in taken)

        def add(s: int, e: int, etype: str, conf: float) -> None:
            if free(s, e):
                taken.append((s, e))
                found.append((s, e, text[s:e], etype, conf))

        # 1. dates
        for m in _DATE_FULL.finditer(text):
            add(m.start(), m.end(), "Date", 0.9)
        for m in _DATE_YEAR.finditer(text):
            add(m.start(1), m.end(1), "Date", 0.8)

        # 2. capitalised sequences (organisations, people, places, products, other)
        hits = self._lexicon_hits(text)
        self._short_orgs = self._short_org_forms(text)
        for m in _SEQ_RE.finditer(text):
            start, end = m.start("name"), m.end("name")
            tokens = list(_TOKEN_RE.finditer(text, start, end))
            while tokens and tokens[0].group() in lx.STOP_START:
                tokens.pop(0)
            role_first = False
            while tokens and tokens[0].group().lower() in _ROLE_SET:   # "CTO Anita Rao"
                tokens.pop(0)
                role_first = True
            if not tokens:
                continue
            full = text[tokens[0].start():m.end("name")]
            if len(tokens) > 1 and any(full.endswith(" " + short) and len(tokens) == len(short.split()) + 1
                                       for short in self._short_orgs):
                tokens.pop(0)                      # "Later Orbit Analytics" -> "Orbit Analytics"
            start = tokens[0].start()
            end = re.sub(r"(?:['’]s|[\-&'’])$", "", text[start:end]).__len__() + start
            titled = role_first or (bool(m.group("title")) and start == m.start("name"))
            overlap = [h for h in hits if h[0] < end and h[1] > start]
            exact = any(h[0] == start and h[1] == end and h[2] != "Concept" for h in overlap)
            result = self._classify(text, start, end, tokens, titled, bool(overlap), exact)
            if result:
                add(start, end, *result)

        # 2b. short forms of organisations already found ("Acme" for "Acme Technologies Inc")
        for _, _, org_name, etype, _ in list(found):
            if etype != "Organization":
                continue
            words = org_name.split()
            while len(words) > 1 and words[-1].rstrip(".") in lx.ORG_SUFFIXES:
                words = words[:-1]
                short = " ".join(words)
                for m in re.finditer(rf"(?<![\w]){re.escape(short)}(?![\w])", text):
                    if short.split()[0] not in lx.STOP_START:
                        add(m.start(), m.end(), "Organization", 0.7)

        # 3. lexicon terms not already covered (lower-case concepts, "scikit-learn", "C++", ...)
        for s, e, etype, conf in hits:
            add(s, e, etype, conf)

        # 4. build entities, with the containing sentence as context
        sentences = split_sentence_spans(text)
        typed = {name.lower() for _, _, name, etype, _ in found if etype != "Other"}
        found = [f for f in found if not (f[3] == "Other" and f[2].lower() in typed)]  # keep the better-typed mention
        entities: list[Entity] = []
        seen: set[tuple[str, str]] = set()
        for s, e, name, etype, conf in sorted(found):
            key = (name.lower(), etype)
            if key in seen:
                continue
            seen.add(key)
            context = next((text[a:b] for a, b in sentences if a <= s < b), "")
            entities.append(Entity(
                name=name, entity_type=etype, source_document=chunk.document,
                description=" ".join(context.split())[:220], confidence=conf,
                page=chunk.page, chunk_id=chunk.chunk_id, method="rules",
            ))
        return entities
