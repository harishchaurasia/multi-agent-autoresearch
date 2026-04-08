"""safe_parse: resilient JSON parsing with one LLM-assisted retry.

Flow:
  1. Attempt ``json.loads(text)`` followed by Pydantic validation.
  2. On failure, ask the LLM to repair the JSON, then try once more.
  3. If still invalid, raise ``ParseError`` with diagnostics.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from utils.llm import LLMClient

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class ParseError(Exception):
    """Raised when JSON cannot be parsed even after one repair attempt."""


def _strip_fences(text: str) -> str:
    """Remove optional markdown code fences and surrounding prose.

    Handles cases where the LLM wraps JSON in ```json ... ``` fences,
    or includes commentary before/after the JSON block.
    """
    text = text.strip()
    # Try to extract content from within code fences first
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    # No fences — try to extract a top-level JSON object or array
    brace_match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if brace_match:
        return brace_match.group(1).strip()
    return text.strip()


def _try_parse(text: str, model_class: Type[T]) -> T:
    """Parse raw text into *model_class*, raising on any error."""
    clean = _strip_fences(text)
    data = json.loads(clean)
    return model_class.model_validate(data)


def safe_parse(text: str, model_class: Type[T], client: LLMClient) -> T:
    """Parse LLM output into a Pydantic model with one retry on failure.

    Parameters
    ----------
    text:
        Raw string returned by the LLM.
    model_class:
        Target Pydantic model class.
    client:
        ``LLMClient`` used for the optional repair call.

    Returns
    -------
    An instance of *model_class*.

    Raises
    ------
    ParseError
        If parsing fails even after the repair attempt.
    """
    # --- first attempt ---
    try:
        return _try_parse(text, model_class)
    except (json.JSONDecodeError, ValidationError) as first_err:
        logger.warning("Initial parse failed (%s). Attempting LLM repair …", first_err)

    # --- repair attempt ---
    schema_hint = json.dumps(model_class.model_json_schema(), indent=2)
    try:
        repaired = client.repair_json(text, schema_hint)
        return _try_parse(repaired, model_class)
    except (json.JSONDecodeError, ValidationError, RuntimeError) as second_err:
        raise ParseError(
            f"Failed to parse output into {model_class.__name__} after repair.\n"
            f"Original text: {text[:500]}\n"
            f"First error: {first_err}\n"
            f"Second error: {second_err}"
        ) from second_err
