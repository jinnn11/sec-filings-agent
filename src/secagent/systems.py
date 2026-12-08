"""The four systems compared. Each takes a question and returns an Answer.

closed_book  the question alone
rag          the question plus the top 8 chunks from hybrid retrieval (one shot)
agent        tools: list releases, search releases (company/period filters), read
             chunks of a release, calculator, submit answer; at most MAX_TURNS turns
oracle       the question plus the full text of the releases that hold the answer
             (an upper bound for reading and arithmetic, not a deployable system)
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field

from secagent import data, llm
from secagent.questions import Question

SCALES = {"units": 1.0, "thousands": 1e3, "millions": 1e6, "billions": 1e9}
MAX_TURNS = 14
RAG_K = 8
READ_MAX_CHUNKS = 3

ANSWER_RULES = """\
Answer with GAAP figures as reported (not adjusted or non-GAAP). Revenue means total \
revenue (net sales). Net income means net income attributable to the company. EPS \
means diluted earnings per share. Give the number with its scale: for example \
$1,234.5 million is answer 1234.5 with scale "millions"; diluted EPS of $1.23 is \
answer 1.23 with scale "units". Percentages are in percent (12.5 means 12.5%) with \
scale "units". Use a negative number for a decrease, loss or lower value."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": ["number", "null"]},
        "scale": {"type": "string", "enum": list(SCALES)},
        "sources": {"type": "array", "items": {"type": "string"}},
        "note": {"type": "string"},
    },
    "required": ["answer", "scale", "sources", "note"],
    "additionalProperties": False,
}


@dataclass
class Answer:
    value: float | None
    raw: dict
    meter: llm.Meter
    tool_calls: int = 0
    steps: list[dict] = field(default_factory=list)
    seen_accessions: list[str] = field(default_factory=list)
    error: str = ""


def parse(raw: dict) -> float | None:
    v = raw.get("answer")
    if v is None:
        return None
    try:
        return float(v) * SCALES.get(raw.get("scale", "units"), 1.0)
    except (TypeError, ValueError):
        return None


def structured(meter, model, effort, system, user) -> dict:
    r = llm.create(
        meter, model=model, effort=effort, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
    )
    try:
        return json.loads(llm.text_of(r))
    except json.JSONDecodeError:
        return {"answer": None, "scale": "units", "sources": [], "note": "unparsable"}


def finish(raw: dict, meter: llm.Meter, **kw) -> Answer:
    return Answer(parse(raw), raw, meter, **kw)


# --- closed book -------------------------------------------------------------------

CLOSED_SYSTEM = (
    "You answer questions about US public companies' reported financial results "
    "from your own knowledge. If you do not know, set answer to null.\n\n" + ANSWER_RULES
)


def closed_book(q: Question, model: str, effort: str) -> Answer:
    m = llm.Meter()
    raw = structured(m, model, effort, CLOSED_SYSTEM, q.question)
    return finish(raw, m)


# --- context helpers ---------------------------------------------------------------


def header(accession: str) -> str:
    r = data.releases()[accession]
    return f"[{accession}] {r.label}"


# --- single-shot RAG ---------------------------------------------------------------

RAG_SYSTEM = (
    "You answer questions about US public companies' reported financial results using "
    "only the excerpts from SEC earnings press releases given with the question. Each "
    "excerpt starts with its release's accession number. If the excerpts do not hold "
    "what you need, set answer to null. Cite the accession numbers you used in "
    "sources.\n\n" + ANSWER_RULES
)


def rag(q: Question, model: str, effort: str, retriever) -> Answer:
    m = llm.Meter()
    hits = retriever.search(q.question, k=RAG_K)
    ctx = "\n\n".join(f"{header(h.chunk.accession)} (chunk {h.chunk.n})\n{h.chunk.text}" for h in hits)
    raw = structured(m, model, effort, RAG_SYSTEM, f"Excerpts:\n\n{ctx}\n\nQuestion: {q.question}")
    seen = list(dict.fromkeys(h.chunk.accession for h in hits))
    return finish(raw, m, seen_accessions=seen)


# --- oracle ------------------------------------------------------------------------


def oracle(q: Question, model: str, effort: str) -> Answer:
    m = llm.Meter()
    docs = "\n\n".join(
        f"=== {header(a)} ===\n{data.release_text(a)}" for a in q.gold_accessions
    )
    raw = structured(
        m, model, effort,
        RAG_SYSTEM.replace("excerpts from", "full text of"),
        f"Releases:\n\n{docs}\n\nQuestion: {q.question}",
    )
    return finish(raw, m, seen_accessions=list(q.gold_accessions))


# --- tool-calling agent ------------------------------------------------------------

AGENT_SYSTEM = f"""\
You are a financial research agent. You answer questions about US public companies' \
results using a library of SEC earnings press releases (2023-2026), which you reach \
only through your tools. Do not answer from memory.

How to work:
- Find the right release for each company and period: list_releases shows a \
company's releases with their period end dates; a fiscal quarter's results are in the \
release whose period ended on that date.
- search_releases finds chunks (e.g. the income statement) inside releases; filter by \
company and period end to stay on the right release.
- read_release returns chunks of one release in full. Check the table's unit ("in \
millions", "in thousands") and the column for the right period.
- Use calculator for every arithmetic step.
- Finish with submit_answer, citing the accession numbers of the releases you used. \
If you cannot find the figures, submit null.

{ANSWER_RULES}"""

TOOLS = [
    {
        "name": "list_releases",
        "description": "List a company's earnings releases: accession number, filing "
        "date, period end date and whether it is a quarterly or annual (Q4) release.",
        "input_schema": {
            "type": "object",
            "properties": {
                "company": {"type": "string", "description": "Ticker or company name"},
                "period_end_from": {"type": "string", "description": "YYYY-MM-DD, optional"},
                "period_end_to": {"type": "string", "description": "YYYY-MM-DD, optional"},
            },
            "required": ["company"],
        },
    },
    {
        "name": "search_releases",
        "description": "Search release chunks by text (hybrid keyword + semantic). "
        "Returns chunk ids with the first lines of each chunk. Filters are optional.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "company": {"type": "string", "description": "Ticker or company name"},
                "period_end_from": {"type": "string", "description": "YYYY-MM-DD"},
                "period_end_to": {"type": "string", "description": "YYYY-MM-DD"},
                "accession": {"type": "string", "description": "Search one release"},
                "k": {"type": "integer", "description": "Number of results, max 10"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_release",
        "description": f"Read up to {READ_MAX_CHUNKS} consecutive chunks of one release "
        "in full, starting at chunk number `start` (0 is the headline).",
        "input_schema": {
            "type": "object",
            "properties": {
                "accession": {"type": "string"},
                "start": {"type": "integer"},
                "count": {"type": "integer"},
            },
            "required": ["accession", "start"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression: numbers, + - * / ** and "
        "parentheses. Example: (3333.9 - 2950.1) / 2950.1 * 100",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the final answer. This ends the task.",
        "input_schema": ANSWER_SCHEMA,
    },
]

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expr: str) -> float:
    expr = expr.replace(",", "").replace("$", "").replace("−", "-")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")

    v = float(ev(ast.parse(expr, mode="eval")))
    if not math.isfinite(v):
        raise ValueError("not a finite number")
    return v


class Tools:
    def __init__(self, retriever):
        self.r = retriever
        self.by_acc: dict[str, list[int]] = {}
        for i, c in enumerate(retriever.chunks):
            self.by_acc.setdefault(c.accession, []).append(i)
        self.seen: list[str] = []

    def _see(self, acc: str) -> None:
        if acc not in self.seen:
            self.seen.append(acc)

    def list_releases(self, company, period_end_from=None, period_end_to=None) -> str:
        t = self.r.resolve_company(company)
        if t is None:
            return f"No company matches {company!r}."
        rows = [
            r for r in data.releases().values()
            if r.ticker == t
            and (not period_end_from or r.period_end >= period_end_from)
            and (not period_end_to or r.period_end <= period_end_to)
        ]
        rows.sort(key=lambda r: r.period_end)
        if not rows:
            return f"No releases for {t} in that range."
        lines = [f"{rows[0].company} ({t}):"]
        for r in rows:
            kind = "annual/Q4" if r.form == "10-K" else "quarterly"
            n = len(self.by_acc.get(r.accession, []))
            lines.append(f"{r.accession}  filed {r.filing_date}  period end {r.period_end}  {kind}  {n} chunks")
        return "\n".join(lines)

    def search_releases(self, query, company=None, period_end_from=None,
                        period_end_to=None, accession=None, k=6) -> str:
        filters = {"period_from": period_end_from, "period_to": period_end_to,
                   "accession": accession}
        if company:
            t = self.r.resolve_company(company)
            if t is None:
                return f"No company matches {company!r}."
            filters["ticker"] = t
        hits = self.r.search(query, k=max(1, min(int(k or 6), 10)), **filters)
        if not hits:
            return "No results."
        out = []
        for h in hits:
            c = h.chunk
            self._see(c.accession)
            first = " ".join(c.text.split())[:240]
            out.append(f"{c.cid} | {c.ticker} period end {c.period_end} filed {c.filing_date} | {first}")
        return "\n".join(out)

    def read_release(self, accession, start=0, count=READ_MAX_CHUNKS) -> str:
        idx = self.by_acc.get(str(accession).split("#")[0])
        if not idx:
            return f"No release {accession!r}. Use list_releases to find accession numbers."
        start = max(0, int(start))
        count = max(1, min(int(count or READ_MAX_CHUNKS), READ_MAX_CHUNKS))
        part = idx[start : start + count]
        if not part:
            return f"This release has chunks 0 to {len(idx) - 1}."
        acc = self.r.chunks[part[0]].accession
        self._see(acc)
        body = "\n\n".join(f"--- chunk {self.r.chunks[i].n} ---\n{self.r.chunks[i].text}" for i in part)
        return f"{header(acc)}; chunks 0 to {len(idx) - 1}\n{body}"

    def calculator(self, expression) -> str:
        try:
            v = calculate(str(expression))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as e:
            return f"Error: {e}"
        return repr(round(v, 10))

    def run(self, name: str, args: dict) -> str:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "run":
            return f"Unknown tool {name}"
        try:
            return fn(**args)
        except TypeError as e:
            return f"Bad arguments: {e}"


def agent(q: Question, model: str, effort: str, retriever, on_step=None,
          without: tuple[str, ...] = ()) -> Answer:
    """`without` drops tools by name, for ablations."""
    m = llm.Meter()
    tool_defs = [t for t in TOOLS if t["name"] not in without]
    if "search_filters" in without:  # search by text only: no company/period/release filter
        tool_defs = [
            {**t, "description": t["description"].replace(" Filters are optional.", ""),
             "input_schema": {"type": "object", "properties": {
                 k: v for k, v in t["input_schema"]["properties"].items() if k in ("query", "k")},
                 "required": ["query"]}}
            if t["name"] == "search_releases" else t
            for t in tool_defs
        ]
    system = AGENT_SYSTEM
    if "list_releases" in without:
        system = "\n".join(
            x for x in system.splitlines() if not x.startswith("- Find the right release"))
    tools = Tools(retriever)
    messages = [{"role": "user", "content": q.question}]
    steps: list[dict] = []
    calls = 0
    for _ in range(MAX_TURNS):
        r = llm.create(m, model=model, effort=effort, system=system,
                       tools=tool_defs, messages=messages)
        messages.append({"role": "assistant", "content": r.content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            break
        results = []
        for u in uses:
            calls += 1
            if u.name == "submit_answer":
                raw = dict(u.input)
                steps.append({"tool": "submit_answer", "input": raw})
                if on_step:
                    on_step(steps[-1])
                return finish(raw, m, tool_calls=calls, steps=steps, seen_accessions=tools.seen)
            out = tools.run(u.name, dict(u.input))
            steps.append({"tool": u.name, "input": dict(u.input), "output": out[:400]})
            if on_step:
                on_step({**steps[-1], "output": out})
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": out})
        messages.append({"role": "user", "content": results})
    return finish({"answer": None, "scale": "units", "sources": [], "note": "no answer within the turn limit"},
                  m, tool_calls=calls, steps=steps, seen_accessions=tools.seen, error="turn_limit")


def strip_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()
