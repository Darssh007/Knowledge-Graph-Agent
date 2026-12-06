"""Exceptions raised by the LLM layer.  ``fatal`` errors will not fix themselves."""
from __future__ import annotations


class LLMError(Exception):
    """Base class for every LLM-related failure."""
    fatal = False


class LLMUnavailableError(LLMError):
    """No API key / SDK problem: the LLM cannot be used at all."""
    fatal = True


class LLMAuthError(LLMError):
    """The API rejected the key (401/403)."""
    fatal = True


class LLMRateLimitError(LLMError):
    """Rate limit still hit after all retries."""


class LLMTimeoutError(LLMError):
    """Request timed out after all retries."""


class LLMConnectionError(LLMError):
    """Network problem after all retries."""


class LLMResponseError(LLMError):
    """The model answered, but not with valid / usable JSON."""
