"""Build the data files for the static replay demo in demo/.

    python scripts/build_demo_data.py

Reads only saved files: data/test_questions.jsonl, results/runs/*.jsonl (smoke runs
skipped), results/summary.csv, results/analysis.json, results/corpus_stats.json,
results/spend.csv, results/errors.csv and results/hand_labels.csv. It makes no model
calls and needs no API key. Standard library only.

Writes compact JSON under demo/data/:

    index.json   headline table, company names, one short row per question
    q/NN.json    100 questions each, in test-file order: the gold answer and its XBRL
                 inputs, and what every system answered (answer, verdict, error label,
                 cost, latency, calls)
    t/NN.json    the agent runs' step-by-step traces for the same 100 questions (tool,
                 arguments, the first ~300 characters of each result), loaded only
                 when a trace is opened

Release labels (ticker, period end, filing date) and SEC EDGAR links come from the
bench's metadata files (BENCH_DIR, default ~/code/sec-earnings-bench) when they are
there; otherwise from what the agent's tools printed in the logs. Email addresses in
release text are replaced with [email]. The output is scanned for anything that looks
like a key or token before it is written.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
RUNS_DIR = RESULTS / "runs"
OUT = REPO / "demo" / "data"
BENCH = Path(os.environ.get("BENCH_DIR", Path.home() / "code" / "sec-earnings-bench"))
GITHUB = "https://github.com/jinnn11/sec-filings-agent"

SHARD = 100         # questions per detail file
PREVIEW = 300       # characters of each tool result kept
LOGGED_CAP = 400    # the harness logged the first 400 characters of each tool result
MAX_TURNS = 14      # secagent.systems.MAX_TURNS

# key, run file, display name, model, what the model gets (card), short form (table)
RUNS = [
    ("closed_book", "closed_book__claude-haiku-5-5", "Closed book", "Claude Haiku 5.5",
     "The question only.",
     "Question only"),
    ("rag", "rag__claude-haiku-5-5", "Single-shot RAG", "Claude Haiku 5.5",
     "The question plus the top 8 chunks from hybrid retrieval (BM25 + embeddings).",
     "Question plus the top 8 retrieved chunks"),
    ("agent", "agent__claude-haiku-5-5", "Tool-calling agent", "Claude Haiku 5.5",
     "Tools to list, search and read releases, a calculator and submit_answer; "
     "at most 14 model turns.",
     "Tools to list, search and read releases; calculator"),
    ("oracle", "oracle__claude-haiku-5-5", "Oracle context", "Claude Haiku 5.5",
     "The full text of the releases that hold the answer (an upper bound, "
     "not a deployable system).",
     "Full text of the releases that hold the answer (upper bound)"),
    ("sonnet", "agent__claude-sonnet-5-5", "Tool-calling agent", "Claude Sonnet 5.5",
     "The same agent and tools; run on the first 200 questions.",
     "Same agent on Claude Sonnet 5.5, first 200 questions"),
    ("no_list", "agent__claude-haiku-5-5__no_list_releases",
     "Agent without list_releases", "Claude Haiku 5.5",
     "Ablation on the first 100 questions: the list_releases tool removed.",
     "First 100 questions, list_releases removed"),
    ("no_list_no_filters", "agent__claude-haiku-5-5__no_list_no_filters",
     "Agent without list_releases or search filters", "Claude Haiku 5.5",
     "Ablation on the first 100 questions: list_releases and every search filter removed.",
     "First 100 questions, list_releases and search filters removed"),
]
AGENT_RUNS = {"agent", "sonnet", "no_list", "no_list_no_filters"}
HEADLINE = ["closed_book", "rag", "agent", "oracle", "sonnet"]
TYPES = ["lookup", "yoy_pct", "two_quarter", "cross_company", "multi_quarter_sum"]

ACC_RE = re.compile(r"\d{10}-\d{2}-\d{6}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
SECRET_RES = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bxox[abpr]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_-]?key|x-api-key|authorization|bearer)\b\s*[:=]\s*\S{12,}"),
    re.compile(r"MODEL_API_KEY"),
    re.compile(r"/(?:Users|home)/[A-Za-z0-9._\-]+/"),
]


# --- helpers -------------------------------------------------------------------------


def sig(x: float | None, digits: int = 4) -> float | None:
    """Round to a few significant digits (costs, tolerances) to keep the JSON short."""
    if x is None:
        return None
    return float(f"{x:.{digits}g}")


def clean_text(s: str) -> str:
    return EMAIL_RE.sub("[email]", s or "").strip()


def preview(text: str) -> str:
    """A short, readable preview of one logged tool result."""
    cut_by_log = len(text) >= LOGGED_CAP
    lines = []
    for ln in clean_text(text).replace("**", "").split("\n"):
        ln = re.sub(r"[ \t ]+", " ", ln).strip()
        if not ln or re.fullmatch(r"[|:\- ]+", ln):  # blank lines and table rule rows
            continue
        ln = re.sub(r"(?:\|\s*:?-{3,}:?\s*)+\|", "|", ln)  # rule rows flattened into a line
        ln = re.sub(r"\|(?:\s*\|)+", "|", ln)  # empty table cells
        lines.append(ln)
    out = "\n".join(lines)
    if len(out) > PREVIEW:
        head = out[:PREVIEW]
        brk = max(head.rfind(" "), head.rfind("\n"))
        if brk >= PREVIEW * 0.8:
            head = head[:brk]
        return head.rstrip(" |,;\n") + " …"
    return out + " …" if cut_by_log else out


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gold_value(qtype: str, vals: list[float]) -> float:
    """How the answer key combines the XBRL inputs (same rules as secagent.taxonomy)."""
    if qtype == "lookup":
        return vals[0]
    if qtype == "yoy_pct":
        return (vals[0] / vals[1] - 1) * 100
    if qtype == "two_quarter":
        return vals[1] - vals[0]
    if qtype == "cross_company":
        return vals[0] - vals[1]
    return sum(vals)


# --- release labels ------------------------------------------------------------------

LIST_HEAD = re.compile(r"^(.+) \(([A-Z0-9.\-]+)\):$")
LIST_ROW = re.compile(
    r"^(\d{10}-\d{2}-\d{6})\s+filed (\d{4}-\d{2}-\d{2})\s+period end (\d{4}-\d{2}-\d{2})\s+"
    r"(quarterly|annual/Q4)")
SEARCH_ROW = re.compile(
    r"^(\d{10}-\d{2}-\d{6})#\d+ \| (\S+) period end (\d{4}-\d{2}-\d{2}) filed (\d{4}-\d{2}-\d{2}) \|")
READ_HEAD = re.compile(
    r"^\[(\d{10}-\d{2}-\d{6})\] (.+) \(([A-Z0-9.\-]+)\) (quarterly|annual/Q4) earnings release, "
    r"filed (\d{4}-\d{2}-\d{2}), period ended (\d{4}-\d{2}-\d{2})")


def release_labels(runs: dict[str, list[dict]]) -> tuple[dict, dict, dict, str]:
    """accession -> [ticker, period_end, filing_date, kind], ticker -> name, ticker -> cik.

    kind is "Q" (quarterly release) or "K" (annual / Q4 release)."""
    meta: dict[str, list] = {}
    names: dict[str, str] = {}
    ciks: dict[str, int] = {}
    source = "logs"
    comp, rel = BENCH / "data" / "companies.csv", BENCH / "data" / "stage2" / "releases.csv"
    if comp.exists():
        for row in read_csv(comp):
            names[row["ticker"]] = row["name"]
            ciks[row["ticker"]] = int(row["cik"])
        source = "bench companies.csv"
    if rel.exists():
        for row in read_csv(rel):
            if row.get("period_end") and row.get("filing_date"):
                kind = "K" if row.get("linked_form") == "10-K" else "Q"
                meta[row["release_accession"]] = [row["ticker"], row["period_end"],
                                                  row["filing_date"], kind]
                if row.get("cik"):
                    ciks.setdefault(row["ticker"], int(row["cik"]))
        source = "bench releases.csv + companies.csv"
    # What the tools printed: fills any gaps when the bench is not available.
    for recs in runs.values():
        for r in recs:
            for s in r.get("steps", []):
                out = s.get("output", "")
                if s["tool"] == "list_releases":
                    lines = out.split("\n")
                    m = LIST_HEAD.match(lines[0])
                    if not m:
                        continue
                    names.setdefault(m.group(2), m.group(1))
                    for ln in lines[1:]:
                        mm = LIST_ROW.match(ln)
                        if mm:
                            meta.setdefault(mm.group(1), [m.group(2), mm.group(3), mm.group(2),
                                                          "K" if mm.group(4) == "annual/Q4" else "Q"])
                elif s["tool"] == "search_releases":
                    for ln in out.split("\n"):
                        mm = SEARCH_ROW.match(ln)
                        if mm:
                            meta.setdefault(mm.group(1), [mm.group(2), mm.group(3), mm.group(4), "Q"])
                elif s["tool"] == "read_release":
                    mm = READ_HEAD.match(out)
                    if mm:
                        names.setdefault(mm.group(3), mm.group(2))
                        meta.setdefault(mm.group(1), [mm.group(3), mm.group(6), mm.group(5),
                                                      "K" if mm.group(4) == "annual/Q4" else "Q"])
    return meta, names, ciks, source


# --- per-run records -----------------------------------------------------------------


def trace(steps: list[dict]) -> list[list]:
    """[tool, arguments, result preview] per step. The submit_answer step keeps no
    arguments here: they are the run's answer, scale, sources and note."""
    out = []
    for s in steps:
        if s["tool"] == "submit_answer":
            out.append(["submit_answer", None, None])
            continue
        args = {k: (clean_text(v) if isinstance(v, str) else v) for k, v in s["input"].items()}
        out.append([s["tool"], args, preview(s.get("output", ""))])
    return out


def run_record(key: str, r: dict, q: dict, err: str | None, hand: tuple[str, str] | None) -> dict:
    raw = r.get("raw") or {}
    rec: dict = {"ok": 1 if r["correct"] else 0}
    steps = r.get("steps") or []
    submitted = any(s["tool"] == "submit_answer" for s in steps)
    if key in AGENT_RUNS and not submitted:
        # The harness fills in a null answer; nothing was submitted.
        rec["end"] = "turn_limit" if r["llm_calls"] >= MAX_TURNS else "no_submit"
        rec.update(a=None, sc=None, p=None)
    else:
        rec.update(a=raw.get("answer"), sc=raw.get("scale"), p=r.get("pred"))
        note = clean_text(raw.get("note", ""))
        if note:
            rec["note"] = note
        src = [clean_text(s) for s in (raw.get("sources") or []) if str(s).strip()]
        if src:
            rec["src"] = src
    if not r["correct"]:
        if err:
            rec["err"] = err
        if hand:
            rec["hand"] = list(hand)
    rec.update(usd=sig(r["dollars"]), sec=round(r["seconds"], 2), tin=r["input_tokens"],
               tout=r["output_tokens"], llm=r["llm_calls"], tools=r["tool_calls"])
    gold = set(q["gold_accessions"])
    if key == "rag":
        rec["ctx"] = list(r.get("seen_accessions") or [])
    if key == "rag" or key in AGENT_RUNS:
        rec["gs"] = len(gold & set(r.get("seen_accessions") or []))
    return rec


# --- main ----------------------------------------------------------------------------


def main() -> int:
    questions = read_jsonl(REPO / "data" / "test_questions.jsonl")
    pos = {q["qid"]: i for i, q in enumerate(questions)}
    runs = {key: read_jsonl(RUNS_DIR / f"{stem}.jsonl") for key, stem, *_ in RUNS}
    by_run = {key: {r["qid"]: r for r in recs} for key, recs in runs.items()}
    stems = {key: stem for key, stem, *_ in RUNS}
    key_of = {stem: key for key, stem in stems.items()}

    # Sanity: every run matches the frozen test file.
    for key, recs in by_run.items():
        for qid, r in recs.items():
            q = questions[pos[qid]]
            assert r["gold"] == q["answer"] and r["tolerance"] == q["tolerance"], (key, qid)
    for q in questions:
        vals = [i["value"] for i in q["inputs"]]
        assert abs(gold_value(q["qtype"], vals) - q["answer"]) <= 1e-6 * max(1.0, abs(q["answer"])), q["qid"]

    errors = {(key_of[row["run"]], row["qid"]): row["label"]
              for row in read_csv(RESULTS / "errors.csv") if row["run"] in key_of}
    hand = {(key_of[row["run"]], row["qid"]): (row["label"], row["reason"])
            for row in read_csv(RESULTS / "hand_labels.csv") if row["run"] in key_of}
    summary = {row["run"]: row for row in read_csv(RESULTS / "summary.csv")}
    analysis = json.loads((RESULTS / "analysis.json").read_text())
    corpus = json.loads((RESULTS / "corpus_stats.json").read_text())
    spend = {row["run"]: row for row in read_csv(RESULTS / "spend.csv")}

    meta, names, ciks, label_source = release_labels(runs)

    # Per-question detail and traces, sharded in test-file order.
    shards: list[dict] = []
    trace_shards: list[dict] = []
    rows = []
    used_tickers: set[str] = set()
    for start in range(0, len(questions), SHARD):
        part = questions[start:start + SHARD]
        accs: set[str] = set()
        items = []
        traces: dict[str, dict] = {}
        for i, q in enumerate(part, start=start):
            res = {}
            flags = ""
            for key, *_ in RUNS:
                r = by_run[key].get(q["qid"])
                if r is None:
                    flags += "."
                    continue
                rec = run_record(key, r, q, errors.get((key, q["qid"])), hand.get((key, q["qid"])))
                res[key] = rec
                flags += "1" if rec["ok"] else "0"
                accs.update(rec.get("ctx", []))
                accs.update(m.group(0) for s in rec.get("src", []) for m in [ACC_RE.match(s)] if m)
                if key in AGENT_RUNS:
                    traces.setdefault(q["qid"], {})[key] = trace(r.get("steps") or [])
            accs.update(q["gold_accessions"])
            items.append({
                "id": q["qid"], "i": i, "type": q["qtype"], "field": q["field"], "unit": q["unit"],
                "q": q["question"], "tk": q["tickers"], "gold": q["answer"], "tol": sig(q["tolerance"], 6),
                "in": [[x["ticker"], x["field"], x["period_type"], x["start"], x["end"], x["value"],
                        x["accession"]] for x in q["inputs"]],
                "ga": q["gold_accessions"],
                "runs": res,
            })
            rows.append([q["qid"], TYPES.index(q["qtype"]), q["tickers"], q["question"], flags])
            used_tickers.update(q["tickers"])
        rel = {a: meta[a] for a in sorted(accs) if a in meta}
        used_tickers.update(v[0] for v in rel.values())
        shards.append({"from": start, "releases": rel, "questions": items})
        trace_shards.append({"from": start, "traces": traces})

    def headline_row(key: str) -> dict:
        s = summary[stems[key]]
        return {
            "key": key, "questions": int(s["questions"]), "correct": int(s["correct"]),
            "acc": sig(float(s["accuracy"]), 6), "lo": sig(float(s["ci95_low"]), 6),
            "hi": sig(float(s["ci95_high"]), 6),
            "usd_per_1k": round(float(s["usd_per_question"]) * 1000, 4),
            "p50": round(float(s["latency_p50_s"]), 3), "p95": round(float(s["latency_p95_s"]), 3),
            "tools_per_q": round(float(s["tool_calls_per_q"]), 2),
        }

    featured = next(
        (q["qid"] for q in questions
         if q["qtype"] == "cross_company"
         and not by_run["rag"][q["qid"]]["correct"]
         and by_run["agent"][q["qid"]]["correct"]
         and by_run["oracle"][q["qid"]]["correct"]),
        questions[0]["qid"])

    index = {
        "github": GITHUB,
        "shard_size": SHARD,
        "preview_chars": PREVIEW,
        "corpus": corpus,
        "spend_total": round(float(spend["TOTAL"]["usd"]), 2) if "TOTAL" in spend else None,
        "runs": [{"key": key, "name": name, "model": model, "about": about, "brief": brief,
                  **{k: v for k, v in headline_row(key).items() if k != "key"}}
                 for key, _, name, model, about, brief in RUNS],
        "headline": HEADLINE,
        "same_questions": analysis.get("same_questions", {}),
        "featured": featured,
        "companies": {t: [names.get(t, t), ciks.get(t)] for t in sorted(used_tickers)},
        "types": TYPES,
        "questions": rows,
    }

    # Nothing secret goes out: scan everything before writing any file.
    def dump(obj) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    blobs = {"index.json": dump(index)}
    for n, (sh, tr) in enumerate(zip(shards, trace_shards, strict=True)):
        blobs[f"q/{n:02d}.json"] = dump(sh)
        blobs[f"t/{n:02d}.json"] = dump(tr)
    hits = [(name, m.group(0)[:40]) for name, text in blobs.items()
            for rx in SECRET_RES for m in rx.finditer(text)]
    if hits:
        print("Refusing to write: possible secrets or local paths found:", hits[:10], file=sys.stderr)
        return 1

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "q").mkdir(parents=True)
    (OUT / "t").mkdir()
    sizes = {}
    for name, text in blobs.items():
        path = OUT / name
        path.write_text(text + "\n", encoding="utf-8")
        sizes[name] = path.stat().st_size
    missing = sum(1 for sh in shards for q in sh["questions"] for a in q["ga"] if a not in sh["releases"])
    print(f"release labels from {label_source}; gold releases without a label: {missing}")
    print(f"featured question: {featured} (#{pos[featured] + 1})")
    print(f"wrote {len(blobs)} files to {OUT.relative_to(REPO)}/, {sum(sizes.values()) / 1e6:.2f} MB in total")
    for prefix in ("index", "q/", "t/"):
        part = [v for k, v in sizes.items() if k.startswith(prefix)]
        print(f"  {prefix:6s} {len(part):2d} files  {sum(part) / 1e3:6.0f} KB  largest {max(part) / 1e3:4.0f} KB")
    print("secret scan: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
