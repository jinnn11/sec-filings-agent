# Results

Every number here comes from a file under `results/`: `summary.csv` and
`RESULTS_TABLES.md` (from `python -m secagent.report`), `retrieval_recall.csv`,
`analysis.json` (from `python -m secagent.analysis`), `hand_labels.csv` and
`spend.csv`. Per-question records, including every agent step, are in `results/runs/`.

Model: Claude Haiku 5.5 at medium effort unless noted. Test set: the frozen 1,000
questions (200 per type) from held-out companies or the held-out time window.

## Headline

| System | Accuracy (95% CI) | $ per 1,000 questions | Latency p50 / p95 | Tool calls per question |
| --- | --- | --- | --- | --- |
| Closed book | 2/1000 = 0.2% (0.1-0.7%) | $0.30 | 2.6 s / 5.7 s | 0 |
| Single-shot RAG (hybrid, top 8 chunks) | 579/1000 = 57.9% (54.8-60.9%) | $0.93 | 2.2 s / 4.0 s | 0 |
| **Tool-calling agent** | **992/1000 = 99.2% (98.4-99.6%)** | **$3.04** | 5.8 s / 10.9 s | 7.3 |
| Oracle context (gold releases given) | 981/1000 = 98.1% (97.1-98.8%) | $2.86 | 1.9 s / 3.2 s | 0 |
| Tool-calling agent, Claude Sonnet 5.5 (first 200 questions) | 189/200 = 94.5% (90.4-96.9%) | $40.56 | 6.2 s / 12.2 s | 6.1 |

Accuracy by question type:

| System | Lookup | YoY % change | Two-quarter change | Cross-company | Multi-quarter sum |
| --- | --- | --- | --- | --- | --- |
| Closed book | 0.5% | 0.5% | 0.0% | 0.0% | 0.0% |
| Single-shot RAG | 86.0% | 61.5% | 73.5% | 12.5% | 56.0% |
| Tool-calling agent | 98.5% | 99.0% | 99.5% | 99.0% | 100.0% |
| Oracle context | 98.0% | 98.0% | 96.5% | 98.0% | 100.0% |

![Accuracy by question type](results/fig_accuracy_by_type.png)

![Accuracy against cost](results/fig_accuracy_vs_cost.png)

Total API spend for the project, smoke tests and ablations included: **$16.00**
(`results/spend.csv`).

## Retrieval

Share of each question's gold releases found in the top 8 chunks for the question
text (no model calls, 1,000 test questions):

| Question type | BM25 | Dense (bge-small) | Hybrid (RRF) |
| --- | --- | --- | --- |
| Lookup | 94.5% | 97.5% | 99.5% |
| YoY % change | 49.5% | 90.5% | 89.0% |
| Two-quarter change | 74.5% | 79.0% | 91.0% |
| Cross-company | 61.2% | 46.0% | 60.2% |
| Multi-quarter sum | 31.3% | 82.4% | 81.8% |
| **All** | **62.2%** | **79.1%** | **84.3%** |

## Why the agent reaches 99% while single-shot RAG gets 57.9%

From `results/analysis.json`:

- **One query can't fetch two companies or four quarters.** RAG had every gold
  release among its 8 chunks for 714 of 1,000 questions. For cross-company
  questions that was 45 of 200, and RAG got 25 of them right (12.5%).
- **Having the right release isn't enough when you only hold 8 chunks of it.** When
  every gold release was in context, RAG was right 531 times out of 714 (74%). The
  chunk with the needed table or column was often missing. RAG mostly declined
  rather than guessed: it returned no number for 376 of 1,000 questions.
- **The agent works the problem step by step.** Across 1,000 questions it made 2,175
  searches, 2,131 reads and 1,218 release listings, and used the calculator on 753
  questions. It saw every gold release in all 1,000 questions and submitted an
  answer in 998.
- **The company/period filters are not what makes the difference.** Every agent run
  listed releases (1,000 of 1,000) and filtered a search (999). But on the first 100
  test questions, the agent scored 98/100 with `list_releases` removed and 99/100
  with `list_releases` and every search filter removed, against 100/100 for the full
  agent. These ablations cost $0.63 together. The gain comes from the loop
  (re-searching with the company and period in the query, reading whole tables,
  calculating), not from metadata access. None of the tools return XBRL values.
  The only metadata a tool shows is each release's company, filing date and period
  end date.
- **The agent edges out the oracle, which has no calculator.** The oracle reads up to
  four full releases (27,252 input tokens per question on average) and does the
  arithmetic itself. Its 19 misses (below) include 3 rounding or arithmetic slips.
  The agent computes with the calculator and has 8 misses. The 95% intervals
  overlap (98.4-99.6% against 97.1-98.8%), so treat the two as on par. On the first
  200 questions the agent scored 200 and the oracle 197.
- **Sonnet 5.5 was not better here.** On the first 200 questions it scored 189 to
  Haiku 5.5's 200, at 13 times the cost per question. In 4 of its 11 misses it
  answered in plain text and never called `submit_answer`, which the harness counts
  as no answer.

## What went wrong (every miss, read by hand)

I read every wrong answer of the three runs that had the right releases in hand
(`results/hand_labels.csv`):

| Reason | Oracle (1,000 q) | Agent, Haiku 5.5 (1,000 q) | Agent, Sonnet 5.5 (200 q) |
| --- | --- | --- | --- |
| Wrong line item (continuing operations, "available to common", two-class, segment total) | 10 | 5 | 4 |
| Restated figure (a prior period as recast in a later release, not as first reported) | 5 | 1 | 1 |
| Rounding or arithmetic | 3 | 0 | 1 |
| Hit the 14-turn limit | 0 | 2 | 0 |
| Answered without calling `submit_answer` | 0 | 0 | 4 |
| Said the figure wasn't there | 0 | 0 | 1 |
| Data error (a release file holds another company's text) | 1 | 0 | 0 |
| **Total** | **19** | **8** | **11** |

![Why answers were wrong](results/fig_error_types.png)

There were no unit or scale slips in any agent or oracle answer. The answer format
(a number plus its scale, converted in code) carries over the main lesson of
sec-earnings-bench. Most of the remaining misses are questions where a release
prints two defensible numbers and the XBRL tag picks one. Examples are net income
against net income available to common shareholders, and EPS from continuing
operations against total EPS. Those are partly ambiguities in the answer key, not
only model errors.

RAG's 421 wrong answers were labeled by rules (`results/errors.csv`, rules in
`src/secagent/taxonomy.py`). 238 were retrieval misses (a gold release never in
context) and 144 were no answer despite the releases being in context. The rest
split into small groups.

## Caveats

- One run per system; Haiku 5.5 and Sonnet 5.5 at medium effort.
- The ablations and the Sonnet run cover only the first 100 or 200 questions of the
  test file, so their intervals are wide.
- Tolerances allow only for the release's own rounding. A system that reports a
  figure rounded more coarsely than the release prints is marked wrong.
- The question generator imports the bench's matcher to keep only figures printed
  in each release. The bench repository is read, never changed.

## Résumé bullets

- Built a tool-calling LLM agent over 4,711 SEC earnings releases that answered 99.2% of 1,000 held-out multi-step financial questions, auto-graded against XBRL, vs 57.9% for single-shot RAG.
- Generated 9,868 exact-answer questions from XBRL facts across 5 types (lookup, YoY %, quarter-over-quarter, cross-company, multi-quarter sum) and froze a 1,000-question test set on held-out companies and dates.
- Built hybrid retrieval (BM25 + bge-small embeddings, reciprocal-rank fusion) over 104K table-aware chunks, lifting top-8 recall of the right release from 62.2% to 84.3%.
- Ran the agent at $3.04 per 1,000 questions (5.8 s median) on Claude Haiku 5.5; it scored 200/200 vs 189/200 for Sonnet 5.5 at 13x the cost, and every miss was read and categorized by hand.
