"""WriterAgent — composes a structured Markdown research report.

Produces the final output of the pipeline.  The report includes a title,
executive summary, one section per sub-question, inline citations, and a
limitations section.  The writer must NOT introduce any facts not present in
the provided input.
"""

from __future__ import annotations

from agents.base import BaseAgent
from models.messages import WriterInput

import json


SYSTEM_PROMPT = """\
You are a research report writer.  You will receive:
- The original research question
- A scope statement
- A list of sub-questions
- A list of verified facts, each tagged with a sub-question, source URL, and
  confidence level

YOUR TASK
Write a well-structured Markdown research report following this outline:

1. **Title** — derived from the research question
2. **Executive Summary** — 3-5 sentence overview of key findings
3. **Sections** — one section per sub-question, each containing:
   - A heading (## level)
   - Prose discussing the relevant facts
   - Inline citations as Markdown links, e.g. [Source Title](URL)
4. **Limitations** — discuss gaps, low-confidence facts, and caveats

STRICT RULES
- Do NOT add any information, claims, or data that is not present in the
  provided facts.  Every statement must be traceable to the input.
- Use only the source URLs provided; do not invent URLs.
- Write in clear, academic prose suitable for a university audience.
- Output Markdown ONLY — no JSON wrapping, no code fences around the whole
  report.
"""


class WriterAgent(BaseAgent):
    """Composes a Markdown research report strictly from verified facts."""

    name = "WriterAgent"

    def run(self, inp: WriterInput, *, use_writer_model: bool = True) -> str:
        """Generate the final Markdown report.

        Parameters
        ----------
        inp : WriterInput
            All data needed for the report.
        use_writer_model : bool
            If True, uses the (possibly upgraded) writer model from the client.

        Returns
        -------
        str
            The Markdown report as a plain string.
        """
        facts_json = json.dumps([f.model_dump(mode="json") for f in inp.all_facts], indent=2)
        user_prompt = (
            f"Research question: {inp.question}\n\n"
            f"Scope: {inp.scope}\n\n"
            f"Sub-questions:\n{json.dumps(inp.sub_questions, indent=2)}\n\n"
            f"Verified facts:\n{facts_json}\n\n"
            "Write the report now."
        )
        model = self.client.writer_model if use_writer_model else None
        report = self._call_llm(SYSTEM_PROMPT, user_prompt, model=model, temperature=0.3)
        self.logger.debug("Report length: %d chars", len(report))
        return report
