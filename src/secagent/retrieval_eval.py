"""Retrieval recall of single-shot RAG, with no model calls: for each test question,
the share of its gold releases that appear among the top-k chunks for the question
text, by retrieval mode and question type.

  python -m secagent.retrieval_eval --modes bm25 dense hybrid --n 1000
"""

from __future__ import annotations

import argparse

import pandas as pd

from secagent import data, questions
from secagent.retrieve import Retriever
from secagent.systems import RAG_K


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid"])
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--k", type=int, default=RAG_K)
    args = p.parse_args(argv)
    r = Retriever(dense="dense" in args.modes or "hybrid" in args.modes)
    rows = []
    for q in questions.load()[: args.n]:
        for mode in args.modes:
            hits = r.search(q.question, k=args.k, mode=mode)
            got = {h.chunk.accession for h in hits}
            gold = set(q.gold_accessions)
            rows.append({
                "qid": q.qid, "qtype": q.qtype, "mode": mode,
                "recall": len(gold & got) / len(gold),
                "all_found": gold <= got,
            })
    df = pd.DataFrame(rows)
    out = data.RESULTS / "retrieval_recall.csv"
    table = df.pivot_table(index="qtype", columns="mode", values="recall", aggfunc="mean")
    table.loc["all"] = df.groupby("mode").recall.mean()
    table = table.round(3)
    table.to_csv(out)
    print(f"Recall of gold releases in the top {args.k} chunks, {df.qid.nunique()} questions")
    print(table.to_string())


if __name__ == "__main__":
    main()
