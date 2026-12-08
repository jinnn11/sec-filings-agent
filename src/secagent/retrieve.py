"""Hybrid retrieval: BM25 and dense embeddings, fused by reciprocal rank (RRF).

Build the index once:  python -m secagent.retrieve build
"""

from __future__ import annotations

import pickle
import sys
import threading
import time
from dataclasses import dataclass
from difflib import get_close_matches

import numpy as np

from secagent import chunks as chunking
from secagent import data
from secagent.bm25 import BM25

CHUNKS = data.INDEX / "chunks.jsonl"
BM25_PATH = data.INDEX / "bm25.pkl"
EMB = data.INDEX / "embeddings.npy"
RRF_K = 60
POOL = 100


@dataclass
class Hit:
    chunk: chunking.Chunk
    score: float


class Retriever:
    def __init__(self, dense: bool = True):
        self.chunks = chunking.load(CHUNKS)
        with open(BM25_PATH, "rb") as f:
            self.bm25: BM25 = pickle.load(f)
        self.emb = np.load(EMB).astype(np.float32) if dense and EMB.exists() else None
        self.encoder = None
        self._lock = threading.Lock()
        self.tickers = np.array([c.ticker for c in self.chunks])
        self.period = np.array([c.period_end for c in self.chunks])
        self.accession = np.array([c.accession for c in self.chunks])
        names = data.releases_by_ticker_name()
        self.by_name = {n.lower(): t for t, n in names.items()}
        self.known = set(self.tickers)

    # -- filters ------------------------------------------------------------------

    def resolve_company(self, company: str | None) -> str | None:
        """A ticker from a ticker or a company name (fuzzy)."""
        if not company:
            return None
        c = company.strip()
        if c.upper() in self.known:
            return c.upper()
        low = c.lower()
        for name, t in self.by_name.items():
            if low == name or (len(low) >= 4 and (low in name or name in low)):
                return t
        m = get_close_matches(low, list(self.by_name), n=1, cutoff=0.75)
        return self.by_name[m[0]] if m else None

    def mask(self, ticker=None, period_from=None, period_to=None, accession=None):
        m = np.ones(len(self.chunks), dtype=bool)
        if ticker:
            m &= self.tickers == ticker
        if period_from:
            m &= self.period >= period_from
        if period_to:
            m &= self.period <= period_to
        if accession:
            m &= self.accession == accession
        return m

    # -- search -------------------------------------------------------------------

    def dense_scores(self, query: str) -> np.ndarray | None:
        if self.emb is None:
            return None
        with self._lock:  # one encoder shared by the worker threads
            if self.encoder is None:
                from secagent.embed import Encoder  # noqa: PLC0415

                self.encoder = Encoder()
            q = self.encoder.encode([query], query=True)[0]
        return np.asarray(self.emb @ q, dtype=np.float32)

    def search(self, query: str, k: int = 8, mode: str = "hybrid", **filters) -> list[Hit]:
        m = self.mask(**filters)
        if not m.any():
            return []
        ranked: list[np.ndarray] = []
        if mode in ("hybrid", "bm25"):
            s = self.bm25.scores(query, m)
            ranked.append(top(s, m))
        if mode in ("hybrid", "dense"):
            d = self.dense_scores(query)
            if d is not None:
                d = d.copy()
                d[~m] = -np.inf
                ranked.append(top(d, m))
        fused: dict[int, float] = {}
        for r in ranked:
            for rank, i in enumerate(r):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [Hit(self.chunks[i], s) for i, s in best]


def top(scores: np.ndarray, mask: np.ndarray, n: int = POOL) -> np.ndarray:
    n = min(n, int(mask.sum()))
    idx = np.argpartition(-scores, n - 1)[:n]
    idx = idx[np.isfinite(scores[idx])]
    return idx[np.argsort(-scores[idx])]


def build() -> None:
    data.INDEX.mkdir(exist_ok=True)
    t = time.time()
    cs = chunking.build_all()
    chunking.save(cs, CHUNKS)
    print(f"{len(cs)} chunks from {len({c.accession for c in cs})} releases "
          f"in {time.time() - t:.0f}s")
    bm = BM25([f"{c.company} {c.ticker} {c.text}" for c in cs])
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"BM25 built in {time.time() - t:.0f}s")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
