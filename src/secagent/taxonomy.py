"""Label each wrong answer with one error type, by rules checked in this order:

  retrieval miss      a release holding the answer was never retrieved or opened
  no answer           the sources were found but the system gave no number
  unit/scale slip     right digits, wrong power of ten
  sign error          right magnitude, wrong sign
  wrong period        matches the figure(s) for another period of the same company
  wrong line item     (lookups) another figure, e.g. adjusted/non-GAAP or a segment
  arithmetic          (computed answers) within 5% of the answer
  made-up number      none of the above: the number is not explained by the sources

Closed-book answers have no sources, so every wrong one is "no answer" or falls
through the number checks. A hand-checked sample is in results/taxonomy_audit.md.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import pandas as pd

from secagent import data, grade

ORDER = ["retrieval miss", "no answer", "unit/scale slip", "sign error",
         "wrong period", "wrong line item", "arithmetic", "made-up number"]


@lru_cache(maxsize=1)
def facts_by_company() -> dict[tuple[str, str, str], list[tuple[str, float]]]:
    """(ticker, field, period_type) -> [(end, value)] for every XBRL fact."""
    a = pd.read_csv(data.STAGE2 / "answers.csv")
    out: dict = defaultdict(list)
    for r in a.itertuples():
        out[(r.ticker, r.field, r.period_type)].append((r.end, float(r.value)))
    return out


def combine(qtype: str, vals: list[float]) -> float | None:
    if qtype in ("lookup",):
        return vals[0]
    if qtype == "yoy_pct":
        return (vals[0] / vals[1] - 1) * 100 if vals[1] else None
    if qtype in ("two_quarter",):
        return vals[1] - vals[0]
    if qtype == "cross_company":
        return vals[0] - vals[1]
    if qtype == "multi_quarter_sum":
        return sum(vals)
    return None


def wrong_period(row: dict, q) -> bool:
    """The prediction equals the question's computation with one input swapped for
    the same company's figure for another period (or the inputs swapped)."""
    pred, tol = row["pred"], row["tolerance"]
    inputs = q.inputs
    vals = [i["value"] for i in inputs]
    facts = facts_by_company()
    for i, inp in enumerate(inputs):
        alts = facts.get((inp["ticker"], inp["field"], inp["period_type"]), [])
        alts = alts + facts.get((inp["ticker"], inp["field"], "quarter"), [])
        for end, v in alts:
            if end == inp["end"] or v == vals[i]:
                continue
            trial = list(vals)
            trial[i] = v
            c = combine(q.qtype, trial)
            if c is not None and abs(pred - c) <= tol * 2:
                return True
    if len(vals) == 2:
        c = combine(q.qtype, vals[::-1])
        if c is not None and abs(pred - c) <= tol and abs(pred - q.answer) > tol:
            return True
    return False


def label(row: dict, q) -> str:
    gold_seen = set(row.get("gold_accessions", [])) <= set(row.get("seen_accessions", []))
    has_sources = row.get("system") in ("rag", "agent", "oracle")
    pred, gold, tol = row["pred"], row["gold"], row["tolerance"]
    if has_sources and not gold_seen:
        return "retrieval miss"
    if pred is None:
        return "no answer"
    if grade.unit_slip(pred, gold, tol):
        return "unit/scale slip"
    if grade.sign_slip(pred, gold, tol):
        return "sign error"
    if wrong_period(row, q):
        return "wrong period"
    if q.qtype == "lookup":
        return "wrong line item"
    if gold and abs(pred - gold) <= 0.05 * abs(gold):
        return "arithmetic"
    return "made-up number"

