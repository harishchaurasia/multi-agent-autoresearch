# AutoResearch — Multi-Agent Research Pipeline

AutoResearch is a Python application that takes a plain-English research question, decomposes it into focused sub-questions, retrieves information from free web sources, summarises and critiques findings, and writes a structured Markdown research report — all orchestrated through a pipeline of five specialised agents.

## Architecture

```
┌───────────┐
│  main.py  │  CLI entry point (argparse, .env loading)
└─────┬─────┘
      │
┌─────▼──────────┐
│  Orchestrator   │  Drives pipeline, validates schemas, enforces critic loop
└─────┬──────────┘
      │
      ├─► PlannerAgent      → decomposes question into sub-questions + keywords
      ├─► RetrieverAgent     → fetches snippets from Wikipedia & DuckDuckGo
      ├─► SummarizerAgent    → extracts sourced facts from snippets
      ├─► CriticAgent        → identifies gaps; may trigger one re-retrieval pass
      └─► WriterAgent        → composes final Markdown report
```

**Data flow:**

1. User submits a research question via the CLI.
2. **PlannerAgent** (LLM) produces 3–6 sub-questions, search keywords, and a scope statement.
3. For each sub-question, **RetrieverAgent** (no LLM) queries Wikipedia and DuckDuckGo, returning text snippets.
4. **SummarizerAgent** (LLM) distils each set of snippets into 3–5 sourced facts with confidence ratings.
5. **CriticAgent** (LLM) reviews all facts, identifies gaps or contradictions, and decides whether another retrieval pass is needed (max 2 total iterations).
6. **WriterAgent** (LLM) composes a structured Markdown report using only the verified facts.
7. The report and a full run trace are saved to disk.

All inter-agent messages are defined as Pydantic models and validated by the orchestrator before being passed forward. Agents communicate only through structured JSON-compatible messages — there is no shared mutable state.

## Agent Responsibilities

| Agent               | LLM? | Responsibility                                                    |
| ------------------- | ---- | ----------------------------------------------------------------- |
| **PlannerAgent**    | Yes  | Decompose question → sub-questions, keywords, scope               |
| **RetrieverAgent**  | No   | Fetch snippets from Wikipedia API + DuckDuckGo Instant Answer API |
| **SummarizerAgent** | Yes  | Extract 3–5 sourced facts per sub-question                        |
| **CriticAgent**     | Yes  | Find gaps/contradictions; decide if re-retrieval is needed        |
| **WriterAgent**     | Yes  | Compose structured Markdown report from verified facts only       |

## Project Structure

```
autoresearch/
├── agents/
│   ├── __init__.py
│   ├── base.py          # BaseAgent with LLM access and safe_parse
│   ├── planner.py       # PlannerAgent
│   ├── retriever.py     # RetrieverAgent (no LLM)
│   ├── summarizer.py    # SummarizerAgent
│   ├── critic.py        # CriticAgent
│   └── writer.py        # WriterAgent
├── models/
│   ├── __init__.py
│   └── messages.py      # All Pydantic schemas
├── utils/
│   ├── __init__.py
│   ├── llm.py           # LLMClient wrapping OpenAI API
│   ├── parser.py        # safe_parse with retry
│   ├── validators.py    # Schema validation helpers
│   ├── tracing.py       # Run-trace recorder
│   └── helpers.py       # slugify, make_timestamp, ensure_dirs
├── outputs/             # Generated reports
├── traces/              # Full run traces (JSON)
├── orchestrator.py      # Pipeline coordinator
├── main.py              # CLI entry point
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### Prerequisites

- Python 3.10 or later
- An OpenAI API key

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd autoresearch

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Copy the example file and add your API key:

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-your-actual-key-here
```

Alternatively, export the variable directly:

```bash
export OPENAI_API_KEY=sk-your-actual-key-here
```

**No other API keys are needed.** All retrieval sources (Wikipedia, DuckDuckGo) are free and keyless.

## How to Run

### Basic usage

```bash
python main.py --question "Explain the architecture and key innovations of the Transformer model."
```

### With a custom writer model

```bash
python main.py --question "What are the environmental and social impacts of lithium mining for electric vehicle batteries?" --writer-model gpt-4o
```

### With verbose logging

```bash
python main.py -v --question "What are the primary mechanisms by which large language models hallucinate, and what mitigation strategies have been proposed?"
```

### All CLI flags

| Flag               | Default           | Description                  |
| ------------------ | ----------------- | ---------------------------- |
| `--question`, `-q` | _(required)_      | Research question            |
| `--writer-model`   | same as `--model` | Model for the WriterAgent    |
| `--model`          | `gpt-4.1-mini`    | Default model for all agents |
| `--verbose`, `-v`  | off               | Enable DEBUG logging         |

## Outputs

- **Reports** are saved to `outputs/report_<slug>_<timestamp>.md`
- **Traces** are saved to `traces/run_trace_<timestamp>.json`

Each trace includes the original question, every agent input/output, the iteration count, the final report path, and a timestamp.

## The Critic Re-query Loop

After the initial retrieval and summarisation pass, the CriticAgent reviews all collected facts against the sub-questions. If it identifies significant gaps — sub-questions with no supporting facts, contradictions, or important missing angles — it sets `requery_needed: true` and proposes refined sub-questions.

The orchestrator then runs another retrieve-and-summarise cycle for those new questions and presents the augmented fact set to the CriticAgent again. This loop runs at most **2 total iterations** to balance thoroughness against cost and latency. If the critic is satisfied after the first pass, no requery occurs.

## Known Limitations

- **Retrieval breadth:** Only Wikipedia and DuckDuckGo Instant Answers are queried. DuckDuckGo's Instant Answer API returns limited data for many queries (it is not a full search engine API). Results may be sparse for niche topics.
- **No PDF / paper retrieval:** Academic papers (arXiv, Semantic Scholar) are not queried. Findings are limited to encyclopaedic and general web knowledge.
- **Single-threaded retrieval:** Sub-questions are processed sequentially. Parallel retrieval could improve latency.
- **Token limits:** Very large fact sets may approach context-window limits. No chunking or summarisation compression is applied.
- **Rate limits:** The OpenAI API is called multiple times per run. High concurrency or rapid successive runs may trigger rate limits.
- **Confidence heuristic:** The confidence rating is an LLM judgement, not a formal metric.

## Estimated Cost per Run

With the default model (`gpt-4.1-mini`):

- **PlannerAgent:** ~500 input tokens, ~300 output tokens
- **SummarizerAgent:** ~1,000 input tokens x 3–6 sub-questions ≈ 3k–6k input tokens, ~1k–2k output tokens
- **CriticAgent:** ~2,000 input tokens, ~300 output tokens (x1–2 iterations)
- **WriterAgent:** ~3,000 input tokens, ~1,500 output tokens

**Typical total:** ~10k–15k input tokens + ~3k–5k output tokens per run.

At `gpt-4.1-mini` pricing this is roughly **$0.01–$0.03 per run**. Using `gpt-4o` for the writer increases cost to approximately **$0.05–$0.10 per run**.
