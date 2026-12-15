"""Chat-completions client for OpenAI-compatible APIs (Groq by default), built on httpx only.

The API key is read from settings on the server and is never included in errors, logs, or responses.
"""
from __future__ import annotations

import logging

import httpx

from config import Settings

log = logging.getLogger("her.llm")


class LLMError(Exception):
    """Provider failure translated into an HTTP status for the API layer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class LLMClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self.s = settings
        self._transport = transport  # injected in tests
        self._http: httpx.Client | None = None

    def complete(self, messages: list[dict], *, temperature: float | None = None, json_mode: bool = False) -> str:
        if not self.s.api_key:
            raise LLMError(503, "LLM_API_KEY is not set on the server")
        payload: dict = {
            "model": self.s.model,
            "messages": messages,
            "temperature": self.s.temperature if temperature is None else temperature,
        }
        if self.s.reasoning_effort:
            payload["reasoning_effort"] = self.s.reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = self._post(payload)
        if resp.status_code == 400 and json_mode:  # some models reject JSON mode: retry once without it
            payload.pop("response_format")
            resp = self._post(payload)
        if resp.status_code == 429:
            raise LLMError(429, "LLM rate limit reached. Try again shortly.")
        if resp.status_code in (401, 403):
            raise LLMError(503, "The LLM provider rejected the API key")
        if resp.status_code >= 400:
            raise LLMError(502, f"LLM provider error (HTTP {resp.status_code})")
        try:
            text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(502, "LLM provider sent an unreadable response") from exc
        if not text:
            raise LLMError(502, "LLM provider sent an empty reply")
        return text

    def _post(self, payload: dict) -> httpx.Response:
        if self._http is None:
            self._http = httpx.Client(timeout=30, transport=self._transport)
        try:
            return self._http.post(
                f"{self.s.base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.s.api_key}"},
            )
        except httpx.TimeoutException as exc:
            raise LLMError(503, "The LLM provider timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMError(503, "Cannot reach the LLM provider") from exc
