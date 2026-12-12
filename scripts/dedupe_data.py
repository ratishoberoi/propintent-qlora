"""De-duplicate splits (exact + MinHash near-dup + embedding cosine > 0.92) and trim to final sizes.

Test is de-duplicated against train+val; val against train; train against itself.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from datasketch import MinHash, MinHashLSH

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = {"train": 3000, "val": 300, "test": 400}
COS_T = 0.92
JAC_T = 0.80


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9£ ]", "", re.sub(r"\s+", " ", t.lower())).strip()


def mh(t: str) -> MinHash:
    m = MinHash(num_perm=128, seed=1)
    t = norm(t)
    for i in range(max(1, len(t) - 4)):
        m.update(t[i : i + 5].encode())
    return m


def load(name):
    return [json.loads(l) for l in open(DATA / f"{name}.raw.jsonl", encoding="utf-8")]


def main():
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    splits = {n: load(n) for n in TARGET}
    stats = {}
    ref_texts: list[str] = []
    ref_exact: set[str] = set()
    lsh = MinHashLSH(threshold=JAC_T, num_perm=128)
    ref_emb = np.zeros((0, 384), dtype=np.float32)

    for name in ["train", "val", "test"]:
        rows = splits[name]
        embs = enc.encode([r["text"] for r in rows], normalize_embeddings=True, batch_size=256,
                          convert_to_numpy=True).astype(np.float32)
        kept, kept_emb = [], []
        c = {"exact": 0, "minhash": 0, "embedding": 0}
        for r, e in zip(rows, embs):
            t = norm(r["text"])
            m = mh(r["text"])
            if t in ref_exact:
                c["exact"] += 1
                continue
            if lsh.query(m):
                c["minhash"] += 1
                continue
            # near-duplicate checks are against EARLIER splits only (test vs train+val, val vs train);
            # within a split we only drop exact duplicates.
            if len(ref_emb) and float((ref_emb @ e).max()) > COS_T:
                c["embedding"] += 1
                continue
            kept.append(r)
            kept_emb.append(e)
            ref_exact.add(t)
            if len(kept) >= TARGET[name]:
                break
        for i, r in enumerate(kept):
            lsh.insert(f"{name}-{i}", mh(r["text"]))
        if len(kept) < TARGET[name]:
            print(f"WARNING: {name} has only {len(kept)} rows after dedupe (target {TARGET[name]})")
        for i, r in enumerate(kept):
            r["id"] = f"{name}-{i:05d}"
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ref_emb = np.vstack([ref_emb, np.array(kept_emb)]) if kept_emb else ref_emb
        stats[name] = {"raw": len(rows), "removed": c, "final": len(kept)}
        print(name, stats[name], flush=True)

    (DATA / "dedupe_log.json").write_text(json.dumps(stats, indent=2))
    sample = DATA / "sample"
    sample.mkdir(exist_ok=True)
    for name in TARGET:
        rows = [json.loads(l) for l in open(DATA / f"{name}.jsonl", encoding="utf-8")][:20]
        with open(sample / f"{name}.sample.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
