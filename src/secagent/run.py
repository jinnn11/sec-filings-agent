"""Run one system on the frozen test questions and save one JSON line per question.

  python -m secagent.run agent --model claude-haiku-5-5 --n 500 --workers 8

Results go to results/runs/<system>__<model>.jsonl. A rerun skips questions already
in that file, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from secagent import data, grade, questions, systems

SYSTEMS = ("closed_book", "rag", "agent", "oracle")
WITHOUT: tuple[str, ...] = ()  # tools dropped for an ablation (--without)
PROJECT_CAP = 60.0  # USD, all runs together, smoke tests included


def project_spend() -> float:
    total = 0.0
    for path in (data.RESULTS / "runs").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            total += json.loads(line).get("dollars", 0.0) or 0.0
    return total


def run_one(system: str, q, model: str, effort: str, retriever) -> dict:
    t = time.time()
    try:
        if system == "closed_book":
            a = systems.closed_book(q, model, effort)
        elif system == "rag":
            a = systems.rag(q, model, effort, retriever)
        elif system == "agent":
            a = systems.agent(q, model, effort, retriever, without=WITHOUT)
        else:
            a = systems.oracle(q, model, effort)
    except Exception as e:  # noqa: BLE001 - record and move on
        return {"qid": q.qid, "qtype": q.qtype, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-800:]}
    return {
        "qid": q.qid,
        "qtype": q.qtype,
        "field": q.field,
        "gold": q.answer,
        "tolerance": q.tolerance,
        "pred": a.value,
        "correct": grade.correct(a.value, q.answer, q.tolerance),
        "unit_slip": grade.unit_slip(a.value, q.answer, q.tolerance),
        "raw": a.raw,
        "dollars": a.meter.dollars,
        "input_tokens": a.meter.input_tokens,
        "output_tokens": a.meter.output_tokens,
        "llm_calls": a.meter.calls,
        "llm_seconds": a.meter.seconds,
        "seconds": time.time() - t,
        "tool_calls": a.tool_calls,
        "seen_accessions": a.seen_accessions,
        "gold_accessions": q.gold_accessions,
        "steps": a.steps,
        "stop_reasons": a.meter.stop_reasons,
        "error": a.error,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("system", choices=SYSTEMS)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--effort", default="medium")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", default="")
    p.add_argument("--max-dollars", type=float, default=5.0, help="stop when spent")
    p.add_argument("--without", nargs="*", default=[], help="agent tools to drop")
    args = p.parse_args(argv)
    global WITHOUT
    WITHOUT = tuple(args.without)

    qs = questions.load()[: args.n]
    out_dir = data.RESULTS / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.system}__{args.model}{'__' + args.tag if args.tag else ''}.jsonl"
    out = out_dir / name
    done = set()
    spent = 0.0
    if out.exists():
        # keep finished rows; drop rows that failed on an API error so they rerun
        kept = []
        for line in out.read_text().splitlines():
            row = json.loads(line)
            if row.get("error", "") in ("", "turn_limit"):
                kept.append(line)
                done.add(row["qid"])
                spent += row.get("dollars", 0.0)
        out.write_text("".join(x + "\n" for x in kept))
    todo = [q for q in qs if q.qid not in done]
    left = PROJECT_CAP - project_spend()
    if left <= 0:
        raise SystemExit(f"project spend cap of ${PROJECT_CAP} reached")
    args.max_dollars = min(args.max_dollars, spent + left)
    print(f"{name}: {len(done)} done, {len(todo)} to run, ${spent:.4f} spent so far", flush=True)

    retriever = None
    if args.system in ("rag", "agent"):
        from secagent.retrieve import Retriever  # noqa: PLC0415

        retriever = Retriever()
    lock = threading.Lock()
    n_ok = n = 0
    stop = threading.Event()

    def task(q):
        if stop.is_set():
            return None
        return run_one(args.system, q, args.model, args.effort, retriever)

    with ThreadPoolExecutor(args.workers) as ex, open(out, "a") as f:
        futures = [ex.submit(task, q) for q in todo]
        for fut in as_completed(futures):
            row = fut.result()
            if row is None:
                continue
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
                n += 1
                n_ok += bool(row.get("correct"))
                spent += row.get("dollars", 0.0)
                if n % 25 == 0 or n == len(todo):
                    print(f"{n}/{len(todo)}  acc {n_ok / n:.3f}  ${spent:.4f}", flush=True)
                if spent >= args.max_dollars and not stop.is_set():
                    print(f"stopping: spent ${spent:.4f} >= ${args.max_dollars}", flush=True)
                    stop.set()


if __name__ == "__main__":
    main()
