# sec-filings-agent

A tool-using LLM agent that answers multi-step financial questions over SEC earnings
press releases, scored automatically against XBRL figures from the matching 10-Q/10-K.

**Live demo:** [jinnn11.github.io/sec-filings-agent](https://jinnn11.github.io/sec-filings-agent/)
replays all 1,000 test questions from the saved runs: each system's answer and cost,
and every step the agent took. No model is called. The page is in `demo/`; its data is
built from `results/runs` by `scripts/build_demo_data.py`.

**Results on 1,000 held-out questions (Claude Haiku 5.5):**

- **The tool-calling agent answered 99.2% exactly right** (992/1000, 95% CI
  98.4-99.6%) at $3.04 per 1,000 questions and 5.8 s median latency. That is
  level with handing the model the right releases outright (98.1%).
- **Single-shot RAG got 57.9%** (12.5% on cross-company questions). One retrieval
  pass rarely fetches two companies or four quarters, and 8 chunks often miss the
  needed table. Closed book: 0.2%.
- **Hybrid retrieval beats either half alone.** The right release is in the top 8
  chunks for 84.3% of questions, against 62.2% for BM25 and 79.1% for embeddings.
- **No unit slips** in any agent answer. In the hand-read misses, the usual cause
  was a defensible but different line item (continuing operations, "available to
  common") or a restated prior-period figure.
- **Claude Sonnet 5.5 as the agent scored 189/200**, against Haiku 5.5's 200/200 on
  the same questions, at 13x the cost.

| System | Accuracy (95% CI) | $ / 1,000 q | p50 / p95 latency |
| --- | --- | --- | --- |
| Closed book | 0.2% (0.1-0.7%) | $0.30 | 2.6 / 5.7 s |
| Single-shot RAG | 57.9% (54.8-60.9%) | $0.93 | 2.2 / 4.0 s |
| **Tool-calling agent** | **99.2% (98.4-99.6%)** | **$3.04** | 5.8 / 10.9 s |
| Oracle context (upper bound) | 98.1% (97.1-98.8%) | $2.86 | 1.9 / 3.2 s |

![Accuracy by question type](results/fig_accuracy_by_type.png)

Full results, ablations and the error analysis are in [RESULTS.md](RESULTS.md). Total
API spend, smoke tests included: $16.00.

![Overview: (a) 4,711 earnings releases are split into 104,317 table-aware chunks in a hybrid BM25 + bge-small-en-v1.5 index, and XBRL facts generate a 9,868-question bank and a frozen 1,000-question test set; (b) closed book, single-shot RAG, a tool-calling agent and an oracle, all on Claude Haiku 5.5, score 0.2%, 57.9%, 99.2% and 98.1% against the XBRL answers](figures/overview.png)
*Figure 1. (a) Earnings releases are split into table-aware chunks and indexed for hybrid search; XBRL facts from the matching 10-Q/10-K are used only as the answer key, to generate the questions and their gold answers. (b) The same model (Claude Haiku 5.5) answers each of the 1,000 frozen test questions four ways, and every answer is graded automatically against the XBRL gold answer within a rounding tolerance; the bars show accuracy.*

## The problem

Questions about a company's results ("How much did Dollar General's net income change
from the quarter ended May 1, 2026 to the quarter ended July 31, 2026?") need the right
releases, the right table and column, the table's unit, and some arithmetic. Each of
those steps is a place to go wrong, and a fluent wrong number looks like a right one.
This project measures how often each kind of system gets such questions exactly
right, what it costs, and where the misses come from.

## Data and questions

- **Corpus.** 4,711 earnings press releases (EX-99.1 exhibits of 8-K filings,
  filed 2023-10-05 to 2026-10-01) from 411 S&P 500 non-financial companies, read in
  place from [sec-earnings-bench](https://github.com/jinnn11/sec-earnings-bench).
  Chunked into 104,317 table-aware chunks (a table split across chunks repeats its
  header rows, so each chunk still says which columns and unit it has).
- **Answer key.** XBRL facts (revenue, net income attributable to the company,
  diluted EPS) filed with each release's 10-Q/10-K, kept only when the figure is
  printed in the release itself. Prior-year comparatives come from the same filing.
  No system ever sees XBRL values: only the question and the release text.
- **Five question types**, each with an exact answer and a tolerance that allows
  only for the release's own rounding (half a cent for EPS; 0.05% or half the
  figure's precision for dollars; propagated through the arithmetic):

  | Type | Example | Releases needed |
  | --- | --- | --- |
  | Lookup | Vertex Pharmaceuticals' total revenue for the quarter ended June 30, 2026 | 1 |
  | YoY % change | % change in Extra Space Storage's six-month revenue vs a year earlier | 1 |
  | Two-quarter change | change in a company's net income between two quarters | 2 |
  | Cross-company | company A's net income minus company B's for the same quarter | 2 |
  | Multi-quarter sum | a company's revenue summed over 2-4 consecutive quarters | 2-4 |

- **Frozen test set.** 1,000 questions (200 per type) drawn with a fixed seed from
  the 9,868-question test/dev bank, on the bench's held-out splits only: companies
  never used for training in the bench (company split), or training companies'
  releases filed July-September 2026 (time split). `data/questions_manifest.json`
  holds counts and SHA-256 hashes; the file is interleaved by type, so any prefix
  (such as the first 500) is balanced.

## Systems

| System | What the model gets |
| --- | --- |
| Closed book | the question only |
| Single-shot RAG | the question plus the top 8 chunks from hybrid retrieval (BM25 + bge-small embeddings, reciprocal-rank fusion) |
| Tool-calling agent | tools to list a company's releases, search chunks with company/period filters, read chunks of a release, a calculator, and submit an answer with cited accession numbers; at most 14 model turns |
| Oracle context | the full text of the releases that hold the answer (an upper bound for reading and arithmetic, not a deployable system) |

All systems answer in the same structured form: a number plus its scale ("1,234.5"
and "millions"), converted to dollars in code, a design carried over from the
bench, where unit slips were 80% of open models' errors.

## How to run

```bash
uv sync --all-extras                      # Python 3.11+
export BENCH_DIR=~/code/sec-earnings-bench  # releases and XBRL facts, read in place
echo "MODEL_API_KEY=..." > .env           # Anthropic API key (gitignored)

python -m secagent.questions              # question bank + frozen test set
python -m secagent.retrieve build         # chunks + BM25 index (about 20 s)
python -m secagent.embed                  # dense embeddings
python -m secagent.retrieval_eval         # retrieval recall, no model calls
python -m secagent.run agent --n 500      # also: closed_book, rag, oracle
python -m secagent.report                 # tables and figures in results/
python app.py                             # Gradio demo
pytest
```

## Layout

```
src/secagent/   questions.py  chunks.py  bm25.py  embed.py  retrieve.py
                systems.py    llm.py     grade.py taxonomy.py run.py  report.py
data/           question bank, frozen test set, manifest
results/        runs/*.jsonl (one line per question), summary tables, figures
app.py          Gradio demo
```
