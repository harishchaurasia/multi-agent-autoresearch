"""Thin wrapper around the OpenAI ChatCompletion API.

Centralises model selection, temperature, and retry logic so that individual
agents never import ``openai`` directly.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from openai import OpenAI, APIError, RateLimitError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4.1-mini"
MAX_RETRIES = 2
RETRY_BACKOFF = 2.0  # seconds


class LLMClient:
    """Manages OpenAI API calls with optional per-use model override."""

    def __init__(self, default_model: str = DEFAULT_MODEL, writer_model: Optional[str] = None):
        self._client = OpenAI()  # picks up OPENAI_API_KEY from env
        self.default_model = default_model
        self.writer_model = writer_model or default_model

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        """Send a chat completion request and return the assistant content.

        Retries on transient API / rate-limit errors up to ``MAX_RETRIES``
        times with exponential back-off.
        """
        chosen_model = model or self.default_model

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self._client.chat.completions.create(
                    model=chosen_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("LLM returned empty content")
                return content.strip()
            except RateLimitError as exc:
                last_err = exc
                wait = RETRY_BACKOFF * attempt
                logger.warning("Rate-limited (attempt %d/%d). Waiting %.1fs …", attempt, MAX_RETRIES, wait)
                time.sleep(wait)
            except APIError as exc:
                last_err = exc
                wait = RETRY_BACKOFF * attempt
                logger.warning("API error (attempt %d/%d): %s. Waiting %.1fs …", attempt, MAX_RETRIES, exc, wait)
                time.sleep(wait)

        raise RuntimeError(f"LLM call failed after {MAX_RETRIES} retries: {last_err}") from last_err

    def repair_json(self, broken_json: str, schema_hint: str) -> str:
        """Ask the LLM to fix malformed JSON so it matches the expected schema."""
        system = (
            "You are a JSON repair assistant. The user will give you broken or "
            "invalid JSON and a target schema description. Return ONLY the "
            "repaired, valid JSON object — no markdown fences, no explanation."
        )
        user = (
            f"Schema description:\n{schema_hint}\n\n"
            f"Broken JSON:\n{broken_json}\n\n"
            "Return the corrected JSON only."
        )
        return self.chat(system, user, temperature=0.0)
