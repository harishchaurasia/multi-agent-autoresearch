"""Small, reusable helper functions for the AutoResearch project."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path


def slugify(text: str, max_words: int = 5) -> str:
    """Convert *text* into a filesystem-safe slug of at most *max_words* words.

    >>> slugify("What are the impacts of lithium mining?")
    'what-are-the-impacts-of'
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = text.split()[:max_words]
    return "-".join(words) or "report"


def make_timestamp() -> str:
    """Return a compact UTC timestamp string suitable for file names.

    Example: ``20260330_153012``
    """
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def ensure_dirs(*paths: str | Path) -> None:
    """Create directories (including parents) if they don't already exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)
