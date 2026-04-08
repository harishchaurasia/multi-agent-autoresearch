"""Base class shared by all LLM-backed agents.

Provides common plumbing: LLM access, structured JSON parsing, and logging.
"""

from __future__ import annotations

import logging
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from utils.llm import LLMClient
from utils.parser import safe_parse

T = TypeVar("T", bound=BaseModel)


class BaseAgent:
    """Abstract base for agents that need LLM access.

    Sub-classes must set ``name`` and implement ``run()``.
    """

    name: str = "BaseAgent"

    def __init__(self, client: LLMClient):
        self.client = client
        self.logger = logging.getLogger(self.name)

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Send a chat request through the shared ``LLMClient``."""
        return self.client.chat(
            system_prompt,
            user_prompt,
            model=model,
            temperature=temperature,
        )

    def _parse(self, text: str, model_class: Type[T]) -> T:
        """Parse LLM text output into *model_class* with retry."""
        return safe_parse(text, model_class, self.client)
