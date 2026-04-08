"""Orchestrator — drives the full AutoResearch multi-agent pipeline.

Pipeline stages:
  1. PlannerAgent  → decompose question into sub-questions + keywords
  2. RetrieverAgent + SummarizerAgent per sub-question → collect facts
  3. CriticAgent   → identify gaps, optionally trigger re-retrieval (max 2 iterations)
  4. WriterAgent   → produce final Markdown report
  5. Persist report and trace to disk
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from agents.planner import PlannerAgent
from agents.retriever import RetrieverAgent
from agents.summarizer import SummarizerAgent
from agents.critic import CriticAgent
from agents.writer import WriterAgent
from models.messages import (
    CriticFact,
    CriticInput,
    CriticOutput,
    PlannerInput,
    PlannerOutput,
    RetrieverInput,
    RetrieverOutput,
    SummarizerInput,
    SummarizerOutput,
    WriterInput,
)
from utils.helpers import ensure_dirs, make_timestamp, slugify
from utils.llm import LLMClient
from utils.tracing import Tracer
from utils.validators import validate_output

logger = logging.getLogger("Orchestrator")

MAX_CRITIC_ITERATIONS = 2
OUTPUTS_DIR = Path("outputs")
TRACES_DIR = Path("traces")


class Orchestrator:
    """Coordinates all agents through the research pipeline."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.planner = PlannerAgent(client)
        self.retriever = RetrieverAgent()
        self.summarizer = SummarizerAgent(client)
        self.critic = CriticAgent(client)
        self.writer = WriterAgent(client)

    def run(self, question: str) -> Path:
        """Execute the full pipeline and return the path to the saved report.

        Parameters
        ----------
        question : str
            The raw research question from the user.

        Returns
        -------
        Path
            File path of the generated Markdown report.
        """
        ensure_dirs(OUTPUTS_DIR, TRACES_DIR)
        tracer = Tracer(question)

        # ── 1. Planning ──────────────────────────────────────────────
        logger.info("Stage 1/4 — Planning …")
        planner_input = PlannerInput(question=question)
        planner_output = self.planner.run(planner_input)
        planner_output = validate_output(planner_output, PlannerOutput)
        tracer.record("PlannerAgent", planner_input, planner_output)

        sub_questions = planner_output.sub_questions
        keywords = planner_output.keywords
        scope = planner_output.scope

        logger.info("  %d sub-questions planned.", len(sub_questions))

        # ── 2. Retrieval + Summarisation ─────────────────────────────
        all_facts: List[CriticFact] = []
        all_facts = self._retrieve_and_summarise(
            sub_questions, keywords, tracer, all_facts,
        )

        # ── 3. Critic loop (max 2 iterations) ───────────────────────
        for iteration in range(MAX_CRITIC_ITERATIONS):
            tracer.set_iteration(iteration)
            logger.info("Stage 3/4 — Critic pass %d/%d …", iteration + 1, MAX_CRITIC_ITERATIONS)

            critic_input = CriticInput(
                all_facts=all_facts,
                sub_questions=sub_questions,
            )
            critic_output = self.critic.run(critic_input)
            critic_output = validate_output(critic_output, CriticOutput)
            tracer.record("CriticAgent", critic_input, critic_output)

            if not critic_output.requery_needed:
                logger.info("  Critic satisfied — no requery needed.")
                break

            logger.info(
                "  Critic requested requery on %d question(s).",
                len(critic_output.requery_questions),
            )

            requery_keywords = [[q] for q in critic_output.requery_questions]
            all_facts = self._retrieve_and_summarise(
                critic_output.requery_questions,
                requery_keywords,
                tracer,
                all_facts,
            )

        # ── 4. Writing ───────────────────────────────────────────────
        logger.info("Stage 4/4 — Writing report …")
        writer_input = WriterInput(
            question=question,
            scope=scope,
            sub_questions=sub_questions,
            all_facts=all_facts,
        )
        report_md = self.writer.run(writer_input)
        tracer.record("WriterAgent", writer_input, {"report": report_md})

        # ── 5. Persist ───────────────────────────────────────────────
        report_path = self._save_report(question, report_md)
        tracer.final_report_path = str(report_path)
        trace_path = tracer.save()

        logger.info("Report saved to %s", report_path)
        logger.info("Trace  saved to %s", trace_path)
        return report_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _retrieve_and_summarise(
        self,
        sub_questions: List[str],
        keywords: List[List[str]],
        tracer: Tracer,
        existing_facts: List[CriticFact],
    ) -> List[CriticFact]:
        """Run retrieval + summarisation for each sub-question and merge facts."""
        facts = list(existing_facts)

        for idx, sq in enumerate(sub_questions):
            kw = keywords[idx] if idx < len(keywords) else [sq]
            logger.info("  Retrieving for sub-question %d/%d: %s", idx + 1, len(sub_questions), sq)

            ret_input = RetrieverInput(sub_question=sq, keywords=kw)
            ret_output = self.retriever.run(ret_input)
            ret_output = validate_output(ret_output, RetrieverOutput)
            tracer.record("RetrieverAgent", ret_input, ret_output)

            logger.info("    %d snippets retrieved.", len(ret_output.snippets))

            sum_input = SummarizerInput(sub_question=sq, snippets=ret_output.snippets)
            sum_output = self.summarizer.run(sum_input)
            sum_output = validate_output(sum_output, SummarizerOutput)
            tracer.record("SummarizerAgent", sum_input, sum_output)

            for fact in sum_output.facts:
                facts.append(CriticFact(
                    sub_question=sq,
                    claim=fact.claim,
                    source_url=fact.source_url,
                    confidence=fact.confidence,
                ))

            logger.info("    %d facts extracted.", len(sum_output.facts))

        return facts

    @staticmethod
    def _save_report(question: str, markdown: str) -> Path:
        """Write the Markdown report to the outputs directory."""
        slug = slugify(question)
        ts = make_timestamp()
        filename = f"report_{slug}_{ts}.md"
        path = OUTPUTS_DIR / filename
        path.write_text(markdown, encoding="utf-8")
        return path
