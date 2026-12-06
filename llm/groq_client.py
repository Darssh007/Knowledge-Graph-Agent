"""Thin, well-behaved wrapper around the Groq chat-completions API.

Responsibilities: JSON-mode requests, retries with back-off for rate limits /
timeouts / 5xx, translation of SDK exceptions into our own ``LLMError``
hierarchy, and JSON parsing.  The SDK client can be injected, which is how the
tests run without a network connection or an API key.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from config.settings import Settings
from llm.errors import (
    LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError,
    LLMResponseError, LLMTimeoutError, LLMUnavailableError,
)
from llm.json_utils import parse_json_object

try:  # the SDK is only needed for live calls
    import groq as _groq
except ImportError:  # pragma: no cover - exercised only without the SDK
    _groq = None

_MAX_BACKOFF_SECONDS = 20.0


class GroqClient:
    """Send a system + user prompt and get back a parsed JSON object."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        timeout: float = 45.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if client is None and not api_key:
            raise LLMUnavailableError(
                "GROQ_API_KEY is not set. Add it to your .env file to enable live "
                "extraction; the rule-based fallback works without it."
            )
        self.model = model
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.temperature = temperature
        self._api_key = api_key
        self._client = client
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "GroqClient":
        return cls(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            temperature=settings.llm_temperature,
        )

    # ------------------------------------------------------------------ helpers
    def _get_client(self):
        if self._client is None:
            if _groq is None:
                raise LLMUnavailableError("The 'groq' package is not installed.")
            # max_retries=0: we implement our own retry loop below.
            self._client = _groq.Groq(api_key=self._api_key, timeout=self.timeout, max_retries=0)
        return self._client

    def _backoff(self, attempt: int, error: Exception | None = None) -> None:
        delay = min(2.0 ** attempt, _MAX_BACKOFF_SECONDS)
        headers = getattr(getattr(error, "response", None), "headers", None)
        if headers is not None:
            try:
                delay = min(float(headers.get("retry-after")), _MAX_BACKOFF_SECONDS)
            except (TypeError, ValueError):
                pass
        self._sleep(delay)

    # --------------------------------------------------------------- public API
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Return the model's answer as a dict, or raise a subclass of ``LLMError``."""
        client = self._get_client()
        last_error: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
                return parse_json_object(content)
            except LLMResponseError as exc:           # bad JSON: retry, it may differ
                last_error = exc
            except Exception as exc:                   # SDK / network errors
                last_error = self._translate(exc)
                if last_error.fatal:
                    raise last_error from exc
            if attempt < self.max_retries:
                self._backoff(attempt, getattr(last_error, "__cause__", None))
        assert last_error is not None
        raise last_error

    def _translate(self, exc: Exception) -> LLMError:
        """Convert any SDK exception into one of our own errors."""
        if isinstance(exc, LLMError):
            return exc
        if _groq is not None:
            if isinstance(exc, _groq.APITimeoutError):
                return self._with_cause(LLMTimeoutError("The Groq API request timed out."), exc)
            if isinstance(exc, _groq.APIConnectionError):
                return self._with_cause(LLMConnectionError("Could not reach the Groq API."), exc)
            if isinstance(exc, (_groq.AuthenticationError, _groq.PermissionDeniedError)):
                return self._with_cause(
                    LLMAuthError("Groq rejected the API key (check GROQ_API_KEY)."), exc)
            if isinstance(exc, _groq.RateLimitError):
                return self._with_cause(LLMRateLimitError("Groq rate limit reached."), exc)
            if isinstance(exc, _groq.APIStatusError):
                status = getattr(exc, "status_code", None)
                text = str(exc).lower()
                if status == 404 or "model" in text and "not" in text and "found" in text:
                    return self._with_cause(LLMError(
                        f"Groq does not know the model '{self.model}'. Check GROQ_MODEL."), exc)
                if status == 400 and "json" in text:
                    return self._with_cause(
                        LLMResponseError("The model could not produce valid JSON."), exc)
                if status is not None and status >= 500:
                    return self._with_cause(LLMConnectionError(f"Groq server error ({status})."), exc)
                return self._with_cause(LLMError(f"Groq API error ({status})."), exc)
        return self._with_cause(LLMError(f"Unexpected LLM error: {type(exc).__name__}"), exc)

    @staticmethod
    def _with_cause(error: LLMError, cause: Exception) -> LLMError:
        error.__cause__ = cause
        return error
