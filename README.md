# An LLM agent that answers questions about company earnings

Answering a question about a company's results, such as "How much did Dollar
General's net income change from the quarter ended May 1, 2026 to the quarter ended
July 31, 2026?", takes the right reports, the right table and column, the table's unit
and some arithmetic. A wrong number reads just like a right one. I built an LLM agent
that answers such questions from 4,711 earnings press releases by searching, reading
and calculating step by step, and graded every answer against the figures the
companies filed with the SEC. On 1,000 test questions fixed in advance, it got 99.2%
exactly right, for about $3 per 1,000 questions, while the common approach of one
search followed by one answer (single-shot RAG) got 57.9% with the same model.

[Live demo](https://jinnn11.github.io/sec-filings-agent/) (replays all 1,000 questions
and every step the agent took; no model is called) · [Full results](RESULTS.md) ·
[Data: sec-earnings-bench](https://github.com/jinnn11/sec-earnings-bench)

![Overview: (a) 4,711 earnings releases are split into 104,317 table-aware chunks in a hybrid BM25 + bge-small-en-v1.5 index, and XBRL facts generate a 9,868-question bank and a frozen 1,000-question test set; (b) closed book, single-shot RAG, a tool-calling agent and an oracle, all on Claude Haiku 5.5, score 0.2%, 57.9%, 99.2% and 98.1% against the XBRL answers](figures/overview.png)
*The same model, Claude Haiku 5.5, answers every test question four ways, and one
grader checks each answer against the figure the company filed with the SEC.*

## What I found

- **The agent did as well as handing the model the right reports outright.** Given the
  exact releases that hold each answer, the same model scored 98.1%. The two results
  are within each other's margin of error, so I treat them as on par.
- **One search rarely gathers two companies or four quarters.** On questions comparing
  two companies, single-shot RAG got 12.5% right and the agent 99%. The agent can
  search again for each company and period, read whole tables and use a calculator.
- **The extra steps were cheap.** The agent made about 7 tool calls per question and
  cost about three times as much as single-shot RAG, with a median of 5.8 seconds per
  question.
- **The agent never got a unit wrong.** Most of its 8 misses were releases that print
  two defensible figures, such as net income before and after preferred dividends,
  where the answer key uses the other one.
- **A larger model didn't help here.** As the agent, Claude Sonnet 5.5 scored lower
  than Claude Haiku 5.5 on the same 200 questions, at 13 times the cost.

## How it works

1. Split 4,711 earnings press releases from 411 S&P 500 non-financial companies, read
   in place from [sec-earnings-bench](https://github.com/jinnn11/sec-earnings-bench),
   into 104,317 table-aware chunks: a table split across chunks repeats its header
   rows, so each chunk still says which columns and unit it has.
2. Generate questions with exact answers from the XBRL facts (revenue, net income,
   diluted EPS) filed with each release's 10-Q or 10-K, keeping a figure only when the
   release itself prints it. There are five types, from a single lookup to a sum over
   up to four quarters, and the test set has 200 of each, drawn only from companies and
   dates that sec-earnings-bench held out. No system ever sees the XBRL values.
3. Index the chunks for hybrid search: BM25 keyword search plus bge-small-en-v1.5
   embeddings, combined by reciprocal-rank fusion.
4. Answer every test question four ways with the same model, Claude Haiku 5.5 at
   medium effort. Every system replies with a number plus its scale ("1,234.5" and
   "millions"), and code converts it to dollars.
5. Grade each answer against the XBRL figure, allowing only for the release's own
   rounding, and read every miss of the runs that had the right releases in hand.

| System | What the model gets |
| --- | --- |
| Closed book | the question only |
| Single-shot RAG | the question plus the top 8 chunks from hybrid search |
| Tool-calling agent | tools to list a company's releases, search chunks with company and period filters, read chunks of a release, a calculator, and a tool to submit the answer with the releases it used; at most 14 model turns |
| Oracle context | the full text of the releases that hold the answer: an upper bound for reading and arithmetic, not a system you could deploy |

Built with Python 3.11 and uv; the Anthropic API; a BM25 index in plain Python and
NumPy; bge-small-en-v1.5 embeddings through transformers and PyTorch; pandas and
matplotlib for the report; Gradio for an interactive app; and plain HTML, CSS and
JavaScript for the replay demo on GitHub Pages. The question types with examples, the
tolerances, how the test set was drawn and the code layout are in
[docs/method.md](docs/method.md).

## Run it

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/), an Anthropic API key, and a
clone of [sec-earnings-bench](https://github.com/jinnn11/sec-earnings-bench) with its
data downloaded (the commands are in its
[docs/reproduce.md](https://github.com/jinnn11/sec-earnings-bench/blob/main/docs/reproduce.md)).
The releases and XBRL facts are read from there in place; nothing is copied.

```bash
uv sync --all-extras                      # Python 3.11+
source .venv/bin/activate
export BENCH_DIR=~/code/sec-earnings-bench  # releases and XBRL facts, read in place
echo "MODEL_API_KEY=..." > .env           # Anthropic API key (gitignored)

python -m secagent.questions              # question bank + frozen test set
python -m secagent.retrieve build         # chunks + BM25 index (about 20 s)
python -m secagent.embed                  # dense embeddings
python -m secagent.retrieval_eval         # retrieval recall, no model calls
python -m secagent.run agent --n 500      # also: closed_book, rag, oracle
python -m secagent.report                 # tables and figures in results/
python -m secagent.analysis               # the numbers behind RESULTS.md's analysis
python app.py                             # Gradio demo
pytest
```

The replay demo is a static page in `demo/`; `scripts/build_demo_data.py` builds its
data from the saved runs in `results/runs/`.

## Results in more detail

Claude Haiku 5.5 at medium effort, on the 1,000 frozen test questions:

| System | Accuracy (95% CI) | $ / 1,000 questions | p50 / p95 latency |
| --- | --- | --- | --- |
| Closed book | 0.2% (0.1-0.7%) | $0.30 | 2.6 / 5.7 s |
| Single-shot RAG | 57.9% (54.8-60.9%) | $0.93 | 2.2 / 4.0 s |
| Tool-calling agent | 99.2% (98.4-99.6%) | $3.04 | 5.8 / 10.9 s |
| Oracle context | 98.1% (97.1-98.8%) | $2.86 | 1.9 / 3.2 s |

- By question type, single-shot RAG ranged from 86.0% on lookups to 12.5% on
  cross-company questions; the agent scored 98.5% to 100% on every type.
- Hybrid search finds more of the releases a question needs than either half alone:
  84.3% of them are in the top 8 chunks, against 62.2% for BM25 and 79.1% for the
  embeddings. Even when every needed release was among its 8 chunks, RAG was right
  only 74% of the time, because the chunk with the needed table or column was often
  missing.
- On the first 100 questions, the agent scored 98 without its release listing and 99
  without the listing and its search filters, against 100 with every tool. The gain
  comes from the loop (searching again, reading whole tables, calculating), not from
  the metadata.
- Total API spend for the project, smoke tests and ablations included: $16.00.

The charts, the ablations, retrieval by question type, every miss read by hand, and the
caveats are in [RESULTS.md](RESULTS.md).

## Data and license

The releases and the XBRL answer key come from SEC EDGAR, through
[sec-earnings-bench](https://github.com/jinnn11/sec-earnings-bench). `data/` holds the
question bank and the frozen test set, and `results/runs/` a record of every question,
answer and agent step. Code: MIT ([LICENSE](LICENSE)).

## Author

Nathan Sankaran · [swaminathansankaran.com](https://www.swaminathansankaran.com) ·
[GitHub](https://github.com/jinnn11)
