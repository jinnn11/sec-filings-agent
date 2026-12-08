"""A small BM25 index (Okapi, k1 1.2, b 0.75) over chunk texts, stored as flat numpy
posting arrays so a corpus of ~100k chunks stays well under a gigabyte."""

from __future__ import annotations

import re
from array import array
from collections import Counter

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOP = frozenset(
    "the a an of and or to in for on by with at from as is was were be been are this "
    "that it its our we what how much did".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        self.vocab: dict[str, int] = {}
        docs, terms, tfs = array("i"), array("i"), array("i")
        lengths = np.zeros(self.n, dtype=np.float32)
        for i, t in enumerate(texts):
            counts = Counter(tokenize(t))
            lengths[i] = sum(counts.values())
            for term, c in counts.items():
                tid = self.vocab.setdefault(term, len(self.vocab))
                docs.append(i)
                terms.append(tid)
                tfs.append(c)
        terms_np = np.frombuffer(terms, dtype=np.int32)
        order = np.argsort(terms_np, kind="stable")
        self.docs = np.frombuffer(docs, dtype=np.int32)[order].copy()
        self.tfs = np.frombuffer(tfs, dtype=np.int32)[order].astype(np.float32)
        df = np.bincount(terms_np, minlength=len(self.vocab))
        self.offsets = np.concatenate([[0], np.cumsum(df)]).astype(np.int64)
        self.idf = np.log(1 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.lengths = lengths
        self.avg = float(lengths.mean()) if self.n else 0.0

    def scores(self, query: str, mask: np.ndarray | None = None) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avg, 1e-9))
        for term in set(tokenize(query)):
            tid = self.vocab.get(term)
            if tid is None:
                continue
            lo, hi = self.offsets[tid], self.offsets[tid + 1]
            idx, tf = self.docs[lo:hi], self.tfs[lo:hi]
            s[idx] += self.idf[tid] * tf * (self.k1 + 1) / (tf + norm[idx])
        if mask is not None:
            s[~mask] = -np.inf
        return s


