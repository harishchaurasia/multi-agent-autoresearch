"""RetrieverAgent — fetches snippets from Wikipedia and DuckDuckGo.

No LLM calls are made; this agent uses only free public APIs.  Errors are
handled gracefully so that a failed source never crashes the pipeline.
"""

from __future__ import annotations

import html
import logging
import re
from typing import List

import requests

from models.messages import RetrieverInput, RetrieverOutput, Snippet

logger = logging.getLogger("RetrieverAgent")

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
DUCKDUCKGO_API = "https://api.duckduckgo.com/"
REQUEST_TIMEOUT = 15  # seconds


class RetrieverAgent:
    """Retrieves text snippets from Wikipedia and DuckDuckGo Instant Answers."""

    name = "RetrieverAgent"

    def __init__(self) -> None:
        self.logger = logging.getLogger(self.name)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "AutoResearch/1.0 (academic project)"})

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, inp: RetrieverInput) -> RetrieverOutput:
        """Retrieve snippets for a single sub-question.

        Parameters
        ----------
        inp : RetrieverInput
            Sub-question text and associated keywords.

        Returns
        -------
        RetrieverOutput
            List of ``Snippet`` objects (may be empty).
        """
        snippets: List[Snippet] = []
        query = " ".join(inp.keywords)

        snippets.extend(self._search_wikipedia(query))
        snippets.extend(self._search_duckduckgo(query))

        if not snippets:
            self.logger.warning("No snippets found for: %s", inp.sub_question)

        return RetrieverOutput(snippets=snippets)

    # ------------------------------------------------------------------
    # Wikipedia helpers
    # ------------------------------------------------------------------

    def _search_wikipedia(self, query: str) -> List[Snippet]:
        """Search Wikipedia and return up to 3 page-extract snippets."""
        results: List[Snippet] = []
        try:
            search_resp = self.session.get(
                WIKIPEDIA_API,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 3,
                    "format": "json",
                },
                timeout=REQUEST_TIMEOUT,
            )
            search_resp.raise_for_status()
            hits = search_resp.json().get("query", {}).get("search", [])
        except (requests.RequestException, ValueError) as exc:
            self.logger.warning("Wikipedia search failed: %s", exc)
            return results

        page_ids = [str(h["pageid"]) for h in hits]
        if not page_ids:
            return results

        try:
            extract_resp = self.session.get(
                WIKIPEDIA_API,
                params={
                    "action": "query",
                    "pageids": "|".join(page_ids),
                    "prop": "extracts",
                    "exintro": True,
                    "explaintext": True,
                    "format": "json",
                },
                timeout=REQUEST_TIMEOUT,
            )
            extract_resp.raise_for_status()
            pages = extract_resp.json().get("query", {}).get("pages", {})
        except (requests.RequestException, ValueError) as exc:
            self.logger.warning("Wikipedia extract fetch failed: %s", exc)
            return results

        for pid, page in pages.items():
            extract = page.get("extract", "").strip()
            title = page.get("title", "")
            if extract:
                results.append(Snippet(
                    text=_truncate(extract, max_chars=1500),
                    url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    title=title,
                ))
        return results

    # ------------------------------------------------------------------
    # DuckDuckGo helpers
    # ------------------------------------------------------------------

    def _search_duckduckgo(self, query: str) -> List[Snippet]:
        """Query the DuckDuckGo Instant Answer API and return snippets."""
        results: List[Snippet] = []
        try:
            resp = self.session.get(
                DUCKDUCKGO_API,
                params={
                    "q": query,
                    "format": "json",
                    "no_redirect": 1,
                    "no_html": 1,
                    "skip_disambig": 1,
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            self.logger.warning("DuckDuckGo request failed: %s", exc)
            return results

        abstract = _clean(data.get("AbstractText", ""))
        abstract_url = data.get("AbstractURL", "")
        abstract_source = data.get("AbstractSource", "DuckDuckGo")
        if abstract:
            results.append(Snippet(
                text=_truncate(abstract, max_chars=1500),
                url=abstract_url or "https://duckduckgo.com",
                title=abstract_source,
            ))

        for topic in data.get("RelatedTopics", []):
            text = _clean(topic.get("Text", ""))
            url = topic.get("FirstURL", "")
            if text and url:
                results.append(Snippet(
                    text=_truncate(text, max_chars=800),
                    url=url,
                    title=topic.get("Name", "DuckDuckGo Related"),
                ))
            # Nested sub-topics
            for sub in topic.get("Topics", []):
                sub_text = _clean(sub.get("Text", ""))
                sub_url = sub.get("FirstURL", "")
                if sub_text and sub_url:
                    results.append(Snippet(
                        text=_truncate(sub_text, max_chars=800),
                        url=sub_url,
                        title=sub.get("Name", "DuckDuckGo Related"),
                    ))

        return results


# ------------------------------------------------------------------
# Module-level utilities
# ------------------------------------------------------------------

def _clean(text: str) -> str:
    """Strip HTML tags and decode entities."""
    text = html.unescape(text)
    return re.sub(r"<[^>]+>", "", text).strip()


def _truncate(text: str, max_chars: int = 1500) -> str:
    """Truncate text to *max_chars*, breaking at sentence boundaries when possible."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_period = cut.rfind(".")
    if last_period > max_chars // 2:
        return cut[: last_period + 1]
    return cut + " …"
