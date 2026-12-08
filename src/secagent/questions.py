"""Build the question bank from XBRL facts.

Every answer is computed from XBRL facts filed with each release's matching 10-Q or
10-K, and only from facts whose value is printed in the release itself (checked with
the bench's own matcher), so each question is answerable from release text. Systems
never see XBRL values: only the question text and the releases.

Question types:
  lookup            one figure from one release
  yoy_pct           year-over-year % change, both figures from the same release
  two_quarter       change between two quarters, each from its own release
  cross_company     company A minus company B for the same quarter end
  multi_quarter_sum sum of 2-4 consecutive quarters, each from its own release

Run:  python -m secagent.questions   (writes data/questions.jsonl)
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal

import pandas as pd

from secagent import data

FIELD_TEXT = {
    "revenue": "total revenue",
    "net_income": "GAAP net income attributable to the company",
    "eps_diluted": "GAAP diluted earnings per share",
}
UNIT = {"revenue": "USD", "net_income": "USD", "eps_diluted": "USD/share"}
TYPES = ("lookup", "yoy_pct", "two_quarter", "cross_company", "multi_quarter_sum")
TIME_TEST = ("2026-07-01", "2026-09-30")


@dataclass(frozen=True)
class Fact:
    ticker: str
    accession: str
    field: str
    period_type: str
    start: str
    end: str
    value: float


@dataclass
class Question:
    qid: str
    qtype: str
    question: str
    answer: float
    unit: str  # USD, USD/share or percent
    tolerance: float
    gold_accessions: list[str]
    tickers: list[str]
    field: str
    split: str = ""
    inputs: list[dict] = field(default_factory=list)  # the XBRL facts used


def fmt_date(d: str) -> str:
    x = date.fromisoformat(d)
    return f"{x.strftime('%B')} {x.day}, {x.year}"


def months(start: str, end: str) -> int:
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    return round(days / 30.44)


def period_text(f: Fact) -> str:
    if f.period_type == "quarter":
        return f"the fiscal quarter ended {fmt_date(f.end)}"
    if f.period_type == "full_year":
        return f"the fiscal year ended {fmt_date(f.end)}"
    n = months(f.start, f.end)
    word = {3: "three", 6: "six", 9: "nine", 12: "twelve"}.get(n, str(n))
    return f"the {word} months ended {fmt_date(f.end)}"


def precision(value: float, fld: str) -> float:
    """Same rule as the bench: a cent for EPS; for USD the largest power of ten (up
    to a million) dividing the value."""
    if fld == "eps_diluted":
        return 0.01
    whole, unit = abs(int(round(value))), 1
    while unit < 10**6 and whole % (unit * 10) == 0:
        unit *= 10
    return float(unit)


def tolerance(value: float, fld: str) -> float:
    """How far an answer may be from one figure: half its precision, or 0.05% of it
    for USD (a release may print a figure rounded to a tenth of a million)."""
    half = precision(value, fld) / 2
    if fld == "eps_diluted":
        return 0.005 + 1e-9
    return max(half, 5e-4 * abs(value))


# --- loading facts -----------------------------------------------------------------


def _bench_matcher():
    sys.path.insert(0, str(data.BENCH / "src"))
    from secbench.grade import find_in_input, input_rows  # noqa: PLC0415

    return find_in_input, input_rows


def load_facts() -> tuple[list[Fact], dict[Fact, Fact]]:
    """Facts printed in their release, and each one's prior-year comparative from the
    same filing (when that is printed in the release too)."""
    find_in_input, input_rows = _bench_matcher()
    rel = data.releases()
    ans = pd.read_csv(data.STAGE2 / "answers.csv")
    ans = ans[(~ans.derived) & ans.release_accession.isin(rel.keys())]
    facts: list[Fact] = []
    prior: dict[Fact, Fact] = {}
    for (ticker, acc), group in ans.groupby(["ticker", "release_accession"]):
        r = rel[acc]
        text = r.path.read_text(encoding="utf-8")
        rows = input_rows(text)
        cf = _companyfacts(r.cik)
        for a in group.itertuples():
            v = Decimal(str(a.value))
            if find_in_input(v, a.field, text, rows) is None:
                continue
            f = Fact(ticker, acc, a.field, a.period_type, a.start, a.end, float(a.value))
            facts.append(f)
            p = _prior_year(cf, a)
            if p is not None and find_in_input(Decimal(str(p[2])), a.field, text, rows):
                prior[f] = Fact(ticker, acc, a.field, a.period_type, p[0], p[1], p[2])
    return facts, prior


def _companyfacts(cik: int) -> dict:
    path = data.COMPANYFACTS / f"CIK{cik:010d}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())["facts"].get("us-gaap", {})


def _prior_year(cf: dict, a) -> tuple[str, str, float] | None:
    """The same tag's value for the period one year earlier, as filed in the same
    10-Q/10-K (its comparative column)."""
    tag = cf.get(a.tag)
    if not tag or not isinstance(a.start, str):
        return None
    unit = "USD/shares" if a.field == "eps_diluted" else "USD"
    s, e = date.fromisoformat(a.start), date.fromisoformat(a.end)
    length = (e - s).days
    for x in tag.get("units", {}).get(unit, []):
        if x.get("accn") != a.linked_accession or "start" not in x:
            continue
        xs, xe = date.fromisoformat(x["start"]), date.fromisoformat(x["end"])
        if 350 <= (e - xe).days <= 380 and abs((xe - xs).days - length) <= 10:
            return x["start"], x["end"], float(x["val"])
    return None


# --- building questions ------------------------------------------------------------


def qid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def company(ticker: str) -> str:
    return data.releases_by_ticker_name().get(ticker, ticker)


def possessive(ticker: str) -> str:
    name = company(ticker)
    return name + ("'" if name.endswith("s") else "'s")


def lookup(f: Fact) -> Question:
    q = (
        f"What was {possessive(f.ticker)} {FIELD_TEXT[f.field]} for "
        f"{period_text(f)}?"
    )
    return Question(
        qid("lookup", f.accession, f.field, f.period_type),
        "lookup", q, f.value, UNIT[f.field], tolerance(f.value, f.field),
        [f.accession], [f.ticker], f.field, inputs=[asdict(f)],
    )


def pct_tolerance(cur: float, prev: float, fld: str) -> float:
    """Worst-case effect of each figure's rounding on the % change, plus 0.05 points."""
    tc, tp = tolerance(cur, fld), tolerance(prev, fld)
    hi = (cur + tc) / (prev - tp) - 1 if prev - tp > 0 else float("inf")
    lo = (cur - tc) / (prev + tp) - 1
    gold = cur / prev - 1
    return 100 * max(hi - gold, gold - lo) + 0.05


def yoy(f: Fact, p: Fact) -> Question | None:
    if p.value <= 0 or f.value == p.value:
        return None
    gold = (f.value / p.value - 1) * 100
    q = (
        f"By what percentage did {possessive(f.ticker)} {FIELD_TEXT[f.field]} change "
        f"in {period_text(f)} compared with the same period a year earlier? "
        "Answer in percent (negative for a decline)."
    )
    return Question(
        qid("yoy", f.accession, f.field, f.period_type), "yoy_pct", q, gold,
        "percent", pct_tolerance(f.value, p.value, f.field), [f.accession],
        [f.ticker], f.field, inputs=[asdict(f), asdict(p)],
    )


def two_quarter(a: Fact, b: Fact) -> Question:
    """b is the later quarter."""
    q = (
        f"How much did {possessive(a.ticker)} {FIELD_TEXT[a.field]} change from "
        f"{period_text(a)} to {period_text(b)}? Give the later quarter minus the "
        "earlier one."
    )
    return Question(
        qid("two_quarter", a.accession, b.accession, a.field), "two_quarter", q,
        b.value - a.value, UNIT[a.field],
        tolerance(a.value, a.field) + tolerance(b.value, b.field),
        [a.accession, b.accession], [a.ticker], a.field, inputs=[asdict(a), asdict(b)],
    )


def cross_company(a: Fact, b: Fact) -> Question:
    q = (
        f"For {period_text(a)}, how much higher was {possessive(a.ticker)} "
        f"{FIELD_TEXT[a.field]} than {possessive(b.ticker)}? Give {a.ticker} minus "
        f"{b.ticker} (negative if {a.ticker}'s was lower)."
    )
    return Question(
        qid("cross", a.accession, b.accession, a.field), "cross_company", q,
        a.value - b.value, UNIT[a.field],
        tolerance(a.value, a.field) + tolerance(b.value, b.field),
        [a.accession, b.accession], [a.ticker, b.ticker], a.field,
        inputs=[asdict(a), asdict(b)],
    )


def multi_sum(chain: list[Fact]) -> Question:
    n = len(chain)
    word = {2: "two", 3: "three", 4: "four"}[n]
    q = (
        f"What was {possessive(chain[0].ticker)} combined {FIELD_TEXT[chain[0].field]} "
        f"over the {word} consecutive fiscal quarters ending {fmt_date(chain[0].end)} "
        f"through {fmt_date(chain[-1].end)}? Add up the {word} quarterly figures."
    )
    return Question(
        qid("sum", *[c.accession for c in chain], chain[0].field), "multi_quarter_sum",
        q, sum(c.value for c in chain), UNIT[chain[0].field],
        sum(tolerance(c.value, c.field) for c in chain),
        [c.accession for c in chain], [chain[0].ticker], chain[0].field,
        inputs=[asdict(c) for c in chain],
    )


def gap(a: Fact, b: Fact) -> int:
    return (date.fromisoformat(b.end) - date.fromisoformat(a.end)).days


def build(facts: list[Fact], prior: dict[Fact, Fact], seed: int = 0) -> list[Question]:
    rel = data.releases()
    out: list[Question] = []
    # the release's own quarter: one quarter fact per (release, field)
    own_q = [f for f in facts if f.period_type == "quarter" and f.end == rel[f.accession].period_end]
    for f in facts:
        out.append(lookup(f))
        if f in prior and (q := yoy(f, prior[f])):
            out.append(q)
    by_cf: dict[tuple[str, str], list[Fact]] = defaultdict(list)
    for f in own_q:
        by_cf[(f.ticker, f.field)].append(f)
    for (_, fld), fs in by_cf.items():
        fs.sort(key=lambda f: f.end)
        for i, a in enumerate(fs):
            for b in fs[i + 1 :]:
                if 80 <= gap(a, b) <= 100 or 355 <= gap(a, b) <= 375:
                    out.append(two_quarter(a, b))
            if fld == "eps_diluted":
                continue
            chain = [a]
            for b in fs[i + 1 :]:
                if 80 <= gap(chain[-1], b) <= 100:
                    chain.append(b)
                    if len(chain) >= 2:
                        out.append(multi_sum(list(chain)))
                    if len(chain) == 4:
                        break
    by_end: dict[tuple[str, str], list[Fact]] = defaultdict(list)
    for f in own_q:
        by_end[(f.end, f.field)].append(f)
    rng = random.Random(seed)
    for (_, _), fs in sorted(by_end.items()):
        fs = sorted(fs, key=lambda f: f.ticker)
        pairs = [(a, b) for i, a in enumerate(fs) for b in fs[i + 1 :]]
        rng.shuffle(pairs)
        for a, b in pairs[: max(2, len(fs))]:
            if rng.random() < 0.5:
                a, b = b, a
            out.append(cross_company(a, b))
    seen: set[str] = set()
    unique = []
    for q in out:
        if q.qid not in seen:
            seen.add(q.qid)
            unique.append(q)
    for q in unique:
        q.split = split_of(q)
    return unique


def split_of(q: Question) -> str:
    """test: only held-out companies (the bench's company split), or only training
    companies with every release in the bench's time-test window (filed Jul-Sep
    2026, after the bench's training releases); dev: only validation companies."""
    comp = dict(zip(data.companies().ticker, data.companies().split, strict=True))
    groups = {comp.get(t) for t in q.tickers}
    rel = data.releases()
    if groups == {"company_test"}:
        return "test"
    if groups == {"validation"}:
        return "dev"
    if groups == {"train"} and all(
        TIME_TEST[0] <= rel[a].filing_date <= TIME_TEST[1] for a in q.gold_accessions
    ):
        return "test"
    return "pool"


def freeze(questions: list[Question], per_type: int, seed: int = 0) -> list[Question]:
    """Draw up to per_type test questions of each type, interleaved by type in a
    fixed shuffled order, so any prefix of the file is balanced across types."""
    rng = random.Random(seed)
    buckets = {}
    for t in TYPES:
        qs = sorted((q for q in questions if q.split == "test" and q.qtype == t), key=lambda q: q.qid)
        rng.shuffle(qs)
        buckets[t] = qs[:per_type]
    out = []
    for i in range(per_type):
        for t in TYPES:
            if i < len(buckets[t]):
                out.append(buckets[t][i])
    return out


def write_jsonl(path, qs: list[Question]) -> str:
    text = "".join(json.dumps(asdict(q), sort_keys=True) + "\n" for q in qs)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def load(path=None) -> list[Question]:
    path = path or data.DATA / "test_questions.jsonl"
    return [Question(**json.loads(line)) for line in path.read_text().splitlines()]


def main() -> None:
    facts, prior = load_facts()
    qs = build(facts, prior)
    data.DATA.mkdir(exist_ok=True)
    # the bank kept in the repo: every test and dev candidate (pool questions, from
    # training companies outside the time window, are only counted)
    bank = [q for q in qs if q.split in ("test", "dev")]
    bank_sha = write_jsonl(data.DATA / "questions.jsonl", bank)
    test = freeze(qs, per_type=200)
    test_sha = write_jsonl(data.DATA / "test_questions.jsonl", test)
    counts = pd.crosstab(pd.Series([q.qtype for q in qs], name="type"), pd.Series([q.split for q in qs], name="split"))
    manifest = {
        "facts_printed_in_release": len(facts),
        "facts_with_printed_prior_year": len(prior),
        "generated_questions": len(qs),
        "bank_questions_test_and_dev": len(bank),
        "bank_sha256": bank_sha,
        "test_questions": len(test),
        "test_sha256": test_sha,
        "test_by_type": pd.Series([q.qtype for q in test]).value_counts().to_dict(),
        "bank_by_type_and_split": {t: counts.loc[t].to_dict() for t in counts.index},
    }
    (data.DATA / "questions_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
