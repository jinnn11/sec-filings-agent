---
title: SEC Filings Agent Replay
emoji: 📑
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Replay 1,000 SEC earnings questions across four systems
---

# SEC Filings Agent Replay

A static replay of the saved runs from
[sec-filings-agent](https://github.com/jinnn11/sec-filings-agent): a tool-calling LLM
agent that answers multi-step financial questions over SEC earnings press releases,
graded automatically against XBRL figures from the matching 10-Q or 10-K.

Browse the 1,000 frozen test questions, filter them by question type or company, and
compare what each system answered: closed book, single-shot RAG, the tool-calling agent
and oracle context (all Claude Haiku 5.5), plus the Claude Sonnet 5.5 agent run on the
first 200 questions and two ablations on the first 100. Every answer shows whether it was
correct, the XBRL gold answer, cost and latency, and for the agent runs, each tool call
with its arguments and a short preview of the result.

Nothing on the page calls a model. It is plain HTML, CSS and JavaScript reading JSON
files that `scripts/build_demo_data.py` builds from the run logs in `results/runs/`.
To rebuild and view it locally from the repository root:

```bash
python3 scripts/build_demo_data.py
python3 -m http.server --directory demo 8000   # then open http://localhost:8000
```
