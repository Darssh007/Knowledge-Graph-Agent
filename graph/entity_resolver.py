"""Entity resolution: merge duplicate mentions into single graph nodes.

Merging is intentionally conservative.  Two mentions become one node only when
their *normalised names* match and their types are compatible (identical, or one
of them is the generic "Other").  Different concrete types stay separate
("Apple" the Organization vs "Apple" the Product).  One extra rule lets a short
organisation name ("Acme") join a longer one ("Acme Technologies") when it is a
token-prefix of exactly ONE longer name.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from core.models import Entity

_TITLES = {"dr", "prof", "professor", "mr", "mrs", "ms", "sir"}
_CORP_SUFFIXES = {"inc", "ltd", "llc", "corp", "corporation", "co", "company", "limited", "pvt", "plc", "gmbh"}


def normalize_name(name: str) -> str:
    """Lower-case, drop titles / corporate suffixes / punctuation (keeps C++, C#, node.js)."""
    text = unicodedata.normalize("NFKC", name or "").lower().strip()
    text = re.sub(r"[^\w\s+#.\-]", " ", text)
    tokens = [t.strip(".") for t in text.split()]
    tokens = [t for t in tokens if t]
    while tokens and tokens[0] in _TITLES | {"the"}:
        tokens.pop(0)
    while len(tokens) > 1 and tokens[-1] in _CORP_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def make_node_id(entity_type: str, norm: str) -> str:
    return f"{entity_type.lower()}:{norm}"


@dataclass
class ResolvedEntity:
    """One merged node of the knowledge graph."""
    node_id: str
    label: str
    entity_type: str
    aliases: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    description: str = ""
    confidence: float | None = None
    mentions: int = 0


@dataclass
class ResolutionResult:
    nodes: list[ResolvedEntity]
    lookup: dict[str, list[str]]           # normalised name -> node ids
    merged_mentions: int                   # mentions that were folded into an existing node

    def node_id_for(self, name: str, entity_type: str | None = None) -> str | None:
        """Find the node for an entity name (preferring the matching type)."""
        ids = self.lookup.get(normalize_name(name), [])
        if not ids:
            return None
        if entity_type:
            for node_id in ids:
                if node_id.startswith(entity_type.lower() + ":"):
                    return node_id
        return ids[0]


def resolve_entities(entities: list[Entity]) -> ResolutionResult:
    """Group entity mentions into :class:`ResolvedEntity` nodes."""
    groups: dict[tuple[str, str], list[Entity]] = {}
    others: list[Entity] = []
    for entity in entities:
        norm = normalize_name(entity.name)
        if not norm:
            continue
        if entity.entity_type == "Other":
            others.append(entity)
        else:
            groups.setdefault((norm, entity.entity_type), []).append(entity)

    # Generic "Other" mentions join an existing concrete node of the same name,
    # but only when that is unambiguous (exactly one concrete type).
    for entity in others:
        norm = normalize_name(entity.name)
        concrete = [key for key in groups if key[0] == norm]
        key = concrete[0] if len(concrete) == 1 else (norm, "Other")
        groups.setdefault(key, []).append(entity)

    # Short organisation names join a longer one when the match is unique.
    org_keys = [k for k in groups if k[1] == "Organization"]
    for short in list(org_keys):
        candidates = [k for k in org_keys if k != short and k[0].startswith(short[0] + " ")]
        if len(candidates) == 1 and short in groups:
            groups[candidates[0]].extend(groups.pop(short))

    nodes: list[ResolvedEntity] = []
    lookup: dict[str, list[str]] = {}
    for (norm, etype), mentions in groups.items():
        forms = Counter(m.name.strip() for m in mentions)
        label = max(forms, key=lambda f: (forms[f], not f.split()[0].strip('.').lower() in _TITLES, len(f)))
        best = max(mentions, key=lambda m: (len(m.description), m.confidence or 0))
        confidences = [m.confidence for m in mentions if m.confidence is not None]
        node = ResolvedEntity(
            node_id=make_node_id(etype, norm), label=label, entity_type=etype,
            aliases=sorted(f for f in forms if f != label),
            sources=sorted({m.source_document for m in mentions}),
            description=best.description, confidence=max(confidences) if confidences else None,
            mentions=len(mentions),
        )
        nodes.append(node)
        lookup.setdefault(norm, []).append(node.node_id)
        # merged short names stay findable under their own normalised name
        for alias in {normalize_name(m.name) for m in mentions}:
            if alias != norm:
                lookup.setdefault(alias, []).append(node.node_id)
    merged = sum(n.mentions for n in nodes) - len(nodes)
    nodes.sort(key=lambda n: (n.entity_type, n.label.lower()))
    return ResolutionResult(nodes=nodes, lookup=lookup, merged_mentions=merged)
