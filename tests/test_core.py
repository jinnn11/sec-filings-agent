import math

import numpy as np
import pytest

from secagent import grade, questions
from secagent.bm25 import BM25
from secagent.chunks import split_text
from secagent.systems import calculate, parse


def test_calculator_basic_and_safe():
    assert calculate("(3,333.9 - 2950.1) / 2950.1 * 100") == pytest.approx(13.0097, rel=1e-4)
    assert calculate("-2 + 3**2") == 7
    for bad in ("__import__('os')", "2**1000", "a + 1", "1/0"):
        with pytest.raises((ValueError, SyntaxError, ZeroDivisionError)):
            calculate(bad)


def test_parse_applies_scale():
    assert parse({"answer": 1234.5, "scale": "millions"}) == 1_234_500_000
    assert parse({"answer": 1.23, "scale": "units"}) == 1.23
    assert parse({"answer": None, "scale": "units"}) is None


def test_grade_tolerance_and_unit_slip():
    gold, tol = 3_333_900_000.0, questions.tolerance(3_333_900_000.0, "revenue")
    assert grade.correct(3_334_000_000.0, gold, tol)  # printed as $3,334.0 million
    assert not grade.correct(3_300_000_000.0, gold, tol)
    assert grade.unit_slip(3_333_900.0, gold, tol)  # thousands read as dollars
    assert grade.unit_slip(3_333_900_000_000.0, gold, tol)
    assert not grade.unit_slip(3_000_000_000.0, gold, tol)
    assert not grade.correct(None, gold, tol)


def test_eps_tolerance_is_half_a_cent():
    tol = questions.tolerance(1.23, "eps_diluted")
    assert grade.correct(1.234, 1.23, tol)
    assert not grade.correct(1.24, 1.23, tol)


def test_precision_matches_bench_rule():
    assert questions.precision(95_359_000_000, "revenue") == 1e6
    assert questions.precision(1_234_567_000, "revenue") == 1e3
    assert questions.precision(1.5, "eps_diluted") == 0.01


def test_pct_tolerance_covers_rounding():
    cur, prev = 1_234_567_000.0, 1_000_000_000.0
    gold = (cur / prev - 1) * 100
    tol = questions.pct_tolerance(cur, prev, "revenue")
    printed = (1234.6e6 / 1000.0e6 - 1) * 100  # as computed from figures in millions
    assert abs(printed - gold) <= tol
    assert tol < 0.2


def test_split_text_repeats_table_header():
    rows = "\n".join(f"| Row {i} | {i},000 |" for i in range(200))
    text = "Condensed statement (in millions)\n| Item | Q2 2026 |\n|---|---|\n" + rows
    parts = split_text(text, max_chars=600)
    assert len(parts) > 3
    for p in parts:
        assert len(p) <= 700
        assert "| Item | Q2 2026 |" in p


def test_bm25_ranks_matching_doc_first():
    docs = ["apple revenue rose", "net income fell sharply", "diluted eps was 1.23"]
    bm = BM25(docs)
    s = bm.scores("diluted EPS")
    assert int(np.argmax(s)) == 2
    m = np.array([True, True, False])
    assert math.isinf(bm.scores("diluted EPS", m)[2])


def test_period_text():
    f = questions.Fact("X", "a", "revenue", "year_to_date", "2026-01-01", "2026-06-30", 1.0)
    assert questions.period_text(f) == "the six months ended June 30, 2026"
