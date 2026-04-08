#!/usr/bin/env python3
"""AutoResearch CLI — multi-agent research pipeline.

Usage examples:
    python main.py --question "Explain the architecture of the Transformer model."
    python main.py --question "Impacts of lithium mining?" --writer-model gpt-4o
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from dotenv import load_dotenv

from orchestrator import Orchestrator
from utils.llm import LLMClient


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="AutoResearch: multi-agent research report generator",
    )
    parser.add_argument(
        "--question", "-q",
        required=True,
        help="The research question to investigate.",
    )
    parser.add_argument(
        "--writer-model",
        default=None,
        help="Optional model override for the WriterAgent (e.g. gpt-4o). "
             "Defaults to the same model used by other agents (gpt-4.1-mini).",
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="Default LLM model for all agents (default: gpt-4.1-mini).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)-18s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY is not set.\n"
            "Export it or add it to a .env file in the project root.\n"
            "  export OPENAI_API_KEY=sk-...",
            file=sys.stderr,
        )
        sys.exit(1)

    client = LLMClient(
        default_model=args.model,
        writer_model=args.writer_model,
    )

    orch = Orchestrator(client)

    print(f"\n{'='*60}")
    print(f"  AutoResearch Pipeline")
    print(f"  Question: {args.question}")
    print(f"  Model: {args.model}  |  Writer model: {args.writer_model or args.model}")
    print(f"{'='*60}\n")

    report_path = orch.run(args.question)

    print(f"\n{'='*60}")
    print(f"  Done!  Report: {report_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
