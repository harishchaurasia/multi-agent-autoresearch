"""PlannerAgent — decomposes a research question into sub-questions.

Receives a raw research question and produces 3-6 focused sub-questions,
recommended search keywords per sub-question, and an overall scope statement.
"""

from __future__ import annotations

from agents.base import BaseAgent
from models.messages import PlannerInput, PlannerOutput


SYSTEM_PROMPT = """\
You are a research-planning assistant.  Given a broad research question you must
decompose it into focused, answerable sub-questions and suggest search keywords.

RULES
- Produce between 3 and 6 sub-questions (inclusive).
- Each sub-question should target one specific aspect of the original question.
- For every sub-question, provide a list of 2-4 concise search keywords or
  phrases that would retrieve relevant results from Wikipedia or a general
  search engine.
- Provide a short overall "scope" statement (1-2 sentences) summarising what
  the research will cover.

OUTPUT FORMAT — strict JSON, no markdown, no commentary:
{
  "sub_questions": ["<sub-question 1>", "..."],
  "keywords": [["kw1a", "kw1b"], ["kw2a", "kw2b"], ...],
  "scope": "<scope statement>"
}

The length of "keywords" MUST equal the length of "sub_questions".
Return ONLY the JSON object."""


class PlannerAgent(BaseAgent):
    """Decomposes a research question into sub-questions and keywords."""

    name = "PlannerAgent"

    def run(self, inp: PlannerInput) -> PlannerOutput:
        """Execute the planning step.

        Parameters
        ----------
        inp : PlannerInput
            Contains the raw research question.

        Returns
        -------
        PlannerOutput
            Sub-questions, keywords, and scope.
        """
        user_prompt = (
            f"Research question:\n{inp.question}\n\n"
            "Produce the JSON plan now."
        )
        raw = self._call_llm(SYSTEM_PROMPT, user_prompt)
        self.logger.debug("Raw planner output: %s", raw)
        return self._parse(raw, PlannerOutput)
