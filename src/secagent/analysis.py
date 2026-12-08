"""Numbers behind RESULTS.md's explanations, from results/runs/ (no model calls).

  python -m secagent.analysis      (writes results/analysis.json)
"""

from __future__ import annotations

import json
from collections import Counter

from secagent import data, questions


def rows(name: str) -> list[dict]:
    return [json.loads(x) for x in (data.RESULTS / "runs" / f"{name}.jsonl").read_text().splitlines()]


def main() -> None:
    qs = questions.load()
    first = {n: {q.qid for q in qs[:n]} for n in (100, 200)}
    rag = rows("rag__claude-haiku-5-5")
    agent = rows("agent__claude-haiku-5-5")
    oracle = rows("oracle__claude-haiku-5-5")
    sonnet = rows("agent__claude-sonnet-5-5")

    def seen_all(r):
        return set(r["gold_accessions"]) <= set(r["seen_accessions"])

    rag_seen = [r for r in rag if seen_all(r)]
    rag_by_type = {}
    for t in questions.TYPES:
        rt = [r for r in rag if r["qtype"] == t]
        rag_by_type[t] = {"questions": len(rt), "gold_in_context": sum(seen_all(r) for r in rt),
                          "correct": sum(r["correct"] for r in rt)}
    tools = Counter(s["tool"] for r in agent for s in r["steps"])
    filtered = sum(
        any(s["tool"] == "search_releases" and any(k in s["input"] for k in ("company", "period_end_from", "period_end_to", "accession"))
            for s in r["steps"]) for r in agent)
    out = {
        "rag": {
            "questions": len(rag),
            "gold_releases_all_in_top8": len(rag_seen),
            "correct_when_gold_in_top8": sum(r["correct"] for r in rag_seen),
            "correct_when_gold_missing": sum(r["correct"] for r in rag if not seen_all(r)),
            "null_answers": sum(r["pred"] is None for r in rag),
            "by_type": rag_by_type,
        },
        "agent_haiku": {
            "questions": len(agent),
            "tool_calls_total": dict(tools),
            "questions_using_list_releases": sum(any(s["tool"] == "list_releases" for s in r["steps"]) for r in agent),
            "questions_using_filtered_search": filtered,
            "questions_using_calculator": sum(any(s["tool"] == "calculator" for s in r["steps"]) for r in agent),
            "gold_releases_all_seen": sum(seen_all(r) for r in agent),
            "submitted": sum(any(s["tool"] == "submit_answer" for s in r["steps"]) for r in agent),
        },
        "same_questions": {
            f"first_{n}": {
                name: sum(r["correct"] for r in rs if r["qid"] in first[n])
                for name, rs in [("agent_haiku", agent), ("oracle_haiku", oracle), ("rag_haiku", rag)]
            } for n in (100, 200)
        },
        "sonnet_agent_200": {
            "correct": sum(r["correct"] for r in sonnet),
            "ended_without_submit": sum(r["error"] == "turn_limit" and r["llm_calls"] < 14 for r in sonnet),
            "haiku_agent_same_200_correct": sum(r["correct"] for r in agent if r["qid"] in first[200]),
        },
    }
    for tag in ("no_list_releases", "no_list_no_filters"):
        rs = rows(f"agent__claude-haiku-5-5__{tag}")
        out["same_questions"]["first_100"][f"agent_haiku_{tag}"] = sum(r["correct"] for r in rs)
    (data.RESULTS / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
