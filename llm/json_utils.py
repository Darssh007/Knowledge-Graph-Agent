"""Helpers for turning raw LLM text into a JSON object safely."""
from __future__ import annotations

import json
import re

from llm.errors import LLMResponseError

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str | None) -> dict:
    """Parse ``text`` into a JSON *object*.

    Tolerates markdown code fences and chatter around the JSON.  Raises
    :class:`LLMResponseError` when no valid JSON object can be recovered.
    """
    if not text or not text.strip():
        raise LLMResponseError("The model returned an empty response.")
    cleaned = _FENCE.sub("", text.strip()).strip()
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= start < end:
        candidates.append(cleaned[start:end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
        raise LLMResponseError("The model returned JSON that is not an object.")
    raise LLMResponseError("The model returned invalid JSON.")
