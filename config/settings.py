"""Central configuration for the Knowledge Graph Agent.

All values come from environment variables, optionally loaded from a ``.env``
file in the project root.  The Groq API key is read ONLY from the
``GROQ_API_KEY`` environment variable and is never printed, logged or stored.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Groq retires models from time to time (llama-3.3-70b-versatile was shut down
# on 16 Aug 2026), so the model is always overridable with GROQ_MODEL.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")

# auto  = use Groq when a key is available, otherwise (or on failure) rule-based
# rules = rule-based fallback only (no network, no API key)
# llm   = Groq only; chunks that fail are skipped (no silent fallback)
EXTRACTION_MODES = ("auto", "rules", "llm")


def _read_number(name: str, default, cast, minimum):
    """Read a positive number from the environment, falling back to ``default``."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings (use ``dataclasses.replace`` to override)."""

    groq_api_key: str | None = field(default=None, repr=False)  # never shown in repr
    groq_model: str = DEFAULT_GROQ_MODEL
    max_file_size_mb: int = 10
    chunk_size: int = 3000
    llm_timeout_seconds: float = 45.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.0

    @property
    def has_api_key(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def api_key_status(self) -> str:
        """Human-readable status that never reveals the key itself."""
        return "configured" if self.has_api_key else "not set"

    @classmethod
    def from_env(cls, load_env_file: bool = True) -> "Settings":
        """Build settings from environment variables (and ``.env`` if present)."""
        if load_env_file:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
        key = (os.getenv("GROQ_API_KEY") or "").strip() or None
        model = (os.getenv("GROQ_MODEL") or "").strip() or DEFAULT_GROQ_MODEL
        return cls(
            groq_api_key=key,
            groq_model=model,
            max_file_size_mb=_read_number("MAX_FILE_SIZE_MB", 10, int, 1),
            chunk_size=_read_number("CHUNK_SIZE", 3000, int, 300),
            llm_timeout_seconds=_read_number("LLM_TIMEOUT_SECONDS", 45.0, float, 1.0),
            llm_max_retries=_read_number("LLM_MAX_RETRIES", 2, int, 0),
            llm_temperature=_read_number("LLM_TEMPERATURE", 0.0, float, 0.0),
        )
