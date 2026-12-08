"""Dense embeddings with BAAI/bge-small-en-v1.5 (33M parameters, 384 dimensions).

Build:  python -m secagent.embed   (reads index/chunks.jsonl, writes index/embeddings.npy)
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_LEN = 512


class Encoder:
    def __init__(self, device: str | None = None):
        import torch  # noqa: PLC0415
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(device).eval()
        if device == "mps":
            self.model = self.model.half()

    def encode(self, texts: list[str], query: bool = False, batch: int = 64) -> np.ndarray:
        if query:
            texts = [QUERY_PREFIX + t for t in texts]
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i : i + batch], padding=True, truncation=True,
                               max_length=MAX_LEN, return_tensors="pt").to(self.device)
                cls = self.model(**enc).last_hidden_state[:, 0]
                cls = self.torch.nn.functional.normalize(cls.float(), dim=-1)
                out.append(cls.cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def build(limit: int | None = None) -> None:
    from secagent import chunks as chunking  # noqa: PLC0415
    from secagent.retrieve import CHUNKS, EMB  # noqa: PLC0415

    cs = chunking.load(CHUNKS)[:limit]
    enc = Encoder()
    texts = [f"{c.company} ({c.ticker}), period ended {c.period_end}\n{c.text}" for c in cs]
    # sort by length so batches pad little; restore order afterwards
    order = np.argsort([len(t) for t in texts])
    vecs = np.zeros((len(texts), 384), dtype=np.float16)
    t = time.time()
    step = 2048
    for i in range(0, len(order), step):
        idx = order[i : i + step]
        vecs[idx] = enc.encode([texts[j] for j in idx]).astype(np.float16)
        done = min(i + step, len(order))
        print(f"{done}/{len(order)} chunks, {time.time() - t:.0f}s", flush=True)
    if limit is None:
        np.save(EMB, vecs)
    print(f"{len(texts)} chunks embedded in {time.time() - t:.0f}s")


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else None)
