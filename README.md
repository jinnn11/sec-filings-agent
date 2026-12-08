# sec-filings-agent

A tool-using LLM agent that answers multi-step financial questions over SEC earnings
press releases, scored automatically against XBRL figures from the matching 10-Q/10-K.

<!-- RESULTS -->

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
