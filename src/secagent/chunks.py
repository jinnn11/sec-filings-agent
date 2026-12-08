"""Split releases into chunks for retrieval.

A chunk is a run of whole lines up to about MAX_CHARS characters. A markdown table is
kept with the heading text just above it where it fits, and a table too long for one
chunk is split between rows with its header rows repeated, so every chunk of a table
still says what its columns are (and often its unit, e.g. "in millions").
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from secagent import data

MAX_CHARS = 2400
HEADER_ROWS = 3


@dataclass
class Chunk:
    cid: str  # accession#n
    accession: str
    ticker: str
    company: str
    filing_date: str
    period_end: str
    form: str
    n: int
    text: str


def is_table(line: str) -> bool:
    return line.lstrip().startswith("|")


def blocks(text: str) -> list[list[str]]:
    """Consecutive table lines form one block; other lines are blocks of one line."""
    out: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if is_table(line) and out and is_table(out[-1][-1]):
            out[-1].append(line)
        else:
            out.append([line])
    return out


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal cur, size
        if cur:
            chunks.append("\n".join(cur))
        cur, size = [], 0

    for block in blocks(text):
        block_size = sum(len(x) + 1 for x in block)
        if size + block_size <= max_chars:
            cur.extend(block)
            size += block_size
            continue
        if is_table(block[0]):
            # keep the text just before the table (its title) with it
            lead = cur[-2:] if cur and not is_table(cur[-1]) else []
            if lead:
                cur = cur[: -len(lead)]
            flush()
            header = block[:HEADER_ROWS]
            cur, size = list(lead), sum(len(x) + 1 for x in lead)
            for i, row in enumerate(block):
                if size + len(row) + 1 > max_chars and len(cur) > len(lead) + HEADER_ROWS:
                    flush()
                    cur = list(lead) + list(header)
                    size = sum(len(x) + 1 for x in cur)
                if i < HEADER_ROWS and row in cur:
                    continue
                cur.append(row[:max_chars])
                size += len(row) + 1
            continue
        flush()
        for line in block:
            for k in range(0, len(line), max_chars):
                piece = line[k : k + max_chars]
                if size + len(piece) + 1 > max_chars:
                    flush()
                cur.append(piece)
                size += len(piece) + 1
    flush()
    return chunks


def release_chunks(accession: str) -> list[Chunk]:
    r = data.releases()[accession]
    text = r.path.read_text(encoding="utf-8")
    text = re.sub(r"<[^>]+>", "", text)  # stray tags such as <sup>
    return [
        Chunk(f"{accession}#{i}", accession, r.ticker, r.company, r.filing_date,
              r.period_end, r.form, i, t)
        for i, t in enumerate(split_text(text))
    ]


def build_all(accessions=None) -> list[Chunk]:
    accs = sorted(accessions or data.releases().keys())
    out: list[Chunk] = []
    for a in accs:
        out.extend(release_chunks(a))
    return out


def save(chunks: list[Chunk], path) -> None:
    with open(path, "w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")


def load(path) -> list[Chunk]:
    with open(path) as f:
        return [Chunk(**json.loads(line)) for line in f]
