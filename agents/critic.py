"""CriticAgent — reviews collected facts for gaps and contradictions.

Decides whether another retrieval pass is needed and, if so, which new or
refined sub-questions to pursue.
"""

from __future__ import annotations

import json

from agents.base import BaseAgent
from models.messages import CriticInput, CriticOutput


SYSTEM_PROMPT = """\
You are a critical research reviewer.  You will receive:
1. A list of factual claims (each tagged with a sub-question, source URL, and
   confidence level).
2. The full set of sub-questions that were supposed to be answered.

YOUR TASK
- Identify factual GAPS: sub-questions that have few or no supporting facts.
- Identify CONTRADICTIONS: conflicting claims from different sources.
- Identify UNANSWERED sub-questions.
- Decide whether another retrieval pass is needed ("requery_needed": true/false).
  Set this to true only when there are significant gaps that could realistically
  be filled with an additional search.
- If requery is needed, propose 1-3 new or refined sub-questions targeting the
  gaps.

STRICT RULES
- Be conservative: do NOT request a requery if the existing facts already cover
  the question adequately.
- If every sub-question has at least one high-confidence fact, set
  "requery_needed" to false.

OUTPUT FORMAT — strict JSON, no markdown, no commentary:
{
  "gaps": ["<description of gap 1>", "..."],
  "requery_needed": true,
  "requery_questions": ["<new sub-question 1>", "..."]
}
Return ONLY the JSON object."""


class CriticAgent(BaseAgent):
    """Reviews all collected facts and decides whether more retrieval is needed."""

    name = "CriticAgent"

    def run(self, inp: CriticInput) -> CriticOutput:
        """Critique the current fact set.

        Parameters
        ----------
        inp : CriticInput
            All facts collected so far and the sub-question list.

        Returns
        -------
        CriticOutput
            Gaps, whether requery is needed, and optional new sub-questions.
        """
        facts_json = json.dumps([f.model_dump(mode="json") for f in inp.all_facts], indent=2)
        user_prompt = (
            f"Sub-questions:\n{json.dumps(inp.sub_questions, indent=2)}\n\n"
            f"Collected facts:\n{facts_json}\n\n"
            "Provide your critique now."
        )
        raw = self._call_llm(SYSTEM_PROMPT, user_prompt)
        self.logger.debug("Raw critic output: %s", raw)
        return self._parse(raw, CriticOutput)
