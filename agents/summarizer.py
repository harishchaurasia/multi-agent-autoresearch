"""SummarizerAgent — distils retrieved snippets into sourced factual claims.

For each sub-question the agent extracts 3-5 relevant facts, attaches the
originating source URL, and flags uncertainty via a confidence rating.
"""

from __future__ import annotations

from agents.base import BaseAgent
from models.messages import SummarizerInput, SummarizerOutput


SYSTEM_PROMPT = """\
You are a research summarisation assistant.  You will receive a sub-question
and a list of text snippets retrieved from public sources.

YOUR TASK
- Extract the 3 to 5 most relevant, distinct factual claims that help answer
  the sub-question.
- Each fact must be directly supported by at least one snippet.
- Attach the source URL of the snippet that best supports each fact.
- Rate your confidence in each fact:
    "high"   — clearly stated and well-sourced
    "medium" — reasonable inference but could benefit from more evidence
    "low"    — mentioned but uncertain, vague, or potentially outdated

STRICT RULES
- Do NOT invent or hallucinate facts not present in the snippets.
- If no snippets are relevant, return an empty facts list.

OUTPUT FORMAT — strict JSON, no markdown, no commentary:
{
  "facts": [
    {
      "claim": "<concise factual statement>",
      "source_url": "<URL>",
      "confidence": "high|medium|low"
    }
  ]
}
Return ONLY the JSON object."""


class SummarizerAgent(BaseAgent):
    """Extracts sourced facts from retrieved snippets for a sub-question."""

    name = "SummarizerAgent"

    def run(self, inp: SummarizerInput) -> SummarizerOutput:
        """Summarise snippets into structured facts.

        Parameters
        ----------
        inp : SummarizerInput
            Sub-question and its associated snippets.

        Returns
        -------
        SummarizerOutput
            List of ``Fact`` objects with claims, URLs, and confidence.
        """
        if not inp.snippets:
            self.logger.warning("No snippets to summarise for: %s", inp.sub_question)
            return SummarizerOutput(facts=[])

        snippets_text = "\n\n".join(
            f"[{i+1}] Title: {s.title}\nURL: {s.url}\nText: {s.text}"
            for i, s in enumerate(inp.snippets)
        )
        user_prompt = (
            f"Sub-question: {inp.sub_question}\n\n"
            f"Snippets:\n{snippets_text}\n\n"
            "Extract facts now."
        )
        raw = self._call_llm(SYSTEM_PROMPT, user_prompt)
        self.logger.debug("Raw summarizer output: %s", raw)
        return self._parse(raw, SummarizerOutput)
