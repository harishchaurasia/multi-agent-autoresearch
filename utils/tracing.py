"""Run-trace recorder.

Accumulates every agent invocation (input + output) during a pipeline run and
serialises the full trace to ``traces/run_trace_<timestamp>.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from utils.helpers import make_timestamp

logger = logging.getLogger(__name__)

TRACES_DIR = Path("traces")


class TraceStep(BaseModel):
    """One agent invocation record."""
    agent: str
    iteration: int
    input_data: Any
    output_data: Any


class Tracer:
    """Collects trace steps and writes them to disk."""

    def __init__(self, question: str):
        self.question = question
        self.steps: List[TraceStep] = []
        self.iteration: int = 0
        self.final_report_path: Optional[str] = None
        self._start_ts = make_timestamp()

    def set_iteration(self, iteration: int) -> None:
        self.iteration = iteration

    def record(self, agent_name: str, input_data: Any, output_data: Any) -> None:
        """Record a single agent step."""
        self.steps.append(TraceStep(
            agent=agent_name,
            iteration=self.iteration,
            input_data=_serialisable(input_data),
            output_data=_serialisable(output_data),
        ))

    def save(self) -> Path:
        """Persist the full trace JSON and return the file path."""
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACES_DIR / f"run_trace_{self._start_ts}.json"

        payload: Dict[str, Any] = {
            "question": self.question,
            "timestamp": self._start_ts,
            "iteration_count": self.iteration + 1,
            "final_report_path": self.final_report_path,
            "steps": [s.model_dump() for s in self.steps],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        logger.info("Trace saved to %s", path)
        return path


def _serialisable(obj: Any) -> Any:
    """Convert Pydantic models / other objects to JSON-safe dicts."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, list):
        return [_serialisable(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _serialisable(v) for k, v in obj.items()}
    return obj
