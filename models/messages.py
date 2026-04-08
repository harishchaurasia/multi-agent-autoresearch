"""Pydantic schemas for all inter-agent messages in the AutoResearch pipeline.

Every agent input and output is represented as a strict Pydantic model so that
the orchestrator can validate data before passing it between agents.
"""

from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class Confidence(str, Enum):
    """Allowed confidence levels for extracted facts."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Snippet(BaseModel):
    """A single text snippet retrieved from an external source."""
    text: str = Field(..., description="Raw text content of the snippet")
    url: str = Field(..., description="Source URL")
    title: str = Field(..., description="Page or article title")


class Fact(BaseModel):
    """A single factual claim extracted by the SummarizerAgent."""
    claim: str = Field(..., description="Concise factual statement")
    source_url: str = Field(..., description="URL backing this claim")
    confidence: Confidence = Field(..., description="high, medium, or low")


class CriticFact(BaseModel):
    """Extended fact record used by the CriticAgent, tagged with its sub-question."""
    sub_question: str
    claim: str
    source_url: str
    confidence: Confidence


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------

class PlannerInput(BaseModel):
    """Input to the PlannerAgent: just the raw research question."""
    question: str


class PlannerOutput(BaseModel):
    """Output from the PlannerAgent."""
    sub_questions: List[str] = Field(
        ..., min_length=3, max_length=6,
        description="3-6 focused sub-questions",
    )
    keywords: List[List[str]] = Field(
        ..., description="Search keywords per sub-question (parallel lists)",
    )
    scope: str = Field(..., description="Overall scope statement")


# ---------------------------------------------------------------------------
# RetrieverAgent
# ---------------------------------------------------------------------------

class RetrieverInput(BaseModel):
    """Input to the RetrieverAgent for a single sub-question."""
    sub_question: str
    keywords: List[str]


class RetrieverOutput(BaseModel):
    """Output from the RetrieverAgent: retrieved snippets."""
    snippets: List[Snippet] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# SummarizerAgent
# ---------------------------------------------------------------------------

class SummarizerInput(BaseModel):
    """Input to the SummarizerAgent for one sub-question's snippets."""
    sub_question: str
    snippets: List[Snippet]


class SummarizerOutput(BaseModel):
    """Output from the SummarizerAgent: extracted facts."""
    facts: List[Fact] = Field(
        default_factory=list,
        description="3-5 relevant facts (may be empty if no snippets are relevant)",
    )


# ---------------------------------------------------------------------------
# CriticAgent
# ---------------------------------------------------------------------------

class CriticInput(BaseModel):
    """Input to the CriticAgent: all facts collected so far + sub-questions."""
    all_facts: List[CriticFact]
    sub_questions: List[str]


class CriticOutput(BaseModel):
    """Output from the CriticAgent."""
    gaps: List[str] = Field(default_factory=list, description="Identified factual gaps")
    requery_needed: bool = Field(..., description="Whether another retrieval pass is needed")
    requery_questions: List[str] = Field(
        default_factory=list,
        description="New or refined sub-questions to re-retrieve",
    )


# ---------------------------------------------------------------------------
# WriterAgent
# ---------------------------------------------------------------------------

class WriterInput(BaseModel):
    """Input to the WriterAgent: everything needed to compose the report."""
    question: str
    scope: str
    sub_questions: List[str]
    all_facts: List[CriticFact]
