"""Where the releases and the XBRL answer key live.

The releases and XBRL facts come from the sec-earnings-bench repository and are read
in place (set BENCH_DIR, default ~/code/sec-earnings-bench). Nothing here copies them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BENCH = Path(os.environ.get("BENCH_DIR", Path.home() / "code" / "sec-earnings-bench"))
STAGE2 = BENCH / "data" / "stage2"
COMPANYFACTS = BENCH / "data" / "raw" / "data.sec.gov" / "api" / "xbrl" / "companyfacts"
RELEASE_DIRS = (STAGE2 / "releases", BENCH / "data" / "releases")

DATA = REPO / "data"
INDEX = REPO / "index"
RESULTS = REPO / "results"


@dataclass(frozen=True)
class Release:
    accession: str
    ticker: str
    cik: int
    company: str
    filing_date: str
    period_end: str
    form: str  # the linked filing: 10-Q or 10-K
    path: Path

    @property
    def label(self) -> str:
        kind = "annual/Q4" if self.form == "10-K" else "quarterly"
        return (
            f"{self.company} ({self.ticker}) {kind} earnings release, filed "
            f"{self.filing_date}, period ended {self.period_end}"
        )


def release_path(cik: int, accession: str) -> Path | None:
    for root in RELEASE_DIRS:
        p = root / f"{int(cik):010d}" / f"{accession}.md"
        if p.exists():
            return p
    return None


@lru_cache(maxsize=1)
def companies() -> pd.DataFrame:
    """ticker, cik, name, sector, split (train / company_test / validation)."""
    return pd.read_csv(BENCH / "data" / "companies.csv")


@lru_cache(maxsize=1)
def releases() -> dict[str, Release]:
    """Every saved, linked release, by accession number."""
    names = dict(zip(companies().ticker, companies().name, strict=True))
    df = pd.read_csv(STAGE2 / "releases.csv")
    df = df[(df.saved) & (df.link_status == "linked")]
    out: dict[str, Release] = {}
    for r in df.itertuples():
        path = release_path(r.cik, r.release_accession)
        if path is None:
            continue
        out[r.release_accession] = Release(
            accession=r.release_accession,
            ticker=r.ticker,
            cik=int(r.cik),
            company=names.get(r.ticker, r.ticker),
            filing_date=str(r.filing_date),
            period_end=str(r.period_end),
            form=str(r.linked_form),
            path=path,
        )
    return out


def release_text(accession: str) -> str:
    return releases()[accession].path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def bench_splits() -> pd.DataFrame:
    """The bench's split of each release: train, time_test, company_test,
    validation or unused (a company-test company's release outside the frozen 148)."""
    df = pd.read_csv(STAGE2 / "releases.csv")
    return df[["release_accession", "ticker", "company_split", "split", "filing_date"]]


@lru_cache(maxsize=1)
def releases_by_ticker_name() -> dict[str, str]:
    """ticker -> company name."""
    c = companies()
    return dict(zip(c.ticker, c.name, strict=True))
