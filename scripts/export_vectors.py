#!/usr/bin/env python3
"""Cache the base embeddings once, so every later experiment is cheap.

The embed pass is the only expensive step in this project. Everything downstream
(protection configs, attacks, HNSW sweeps) reads this cache, which is what makes
the whole study reproducible in seconds on a judge's machine.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag import index as vindex  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/db/bge_small_recursive")
    ap.add_argument("--out", default="data/vectors/bge_small_recursive.npz")
    args = ap.parse_args()

    cli = vindex.client(args.db)
    col = cli.get_collection("vault")
    got = col.get(include=["embeddings", "documents", "metadatas"])
    ids = got["ids"]
    order = np.argsort(ids)
    ids = [ids[i] for i in order]
    vecs = np.asarray(got["embeddings"], dtype=np.float32)[order]
    docs = [got["documents"][i] for i in order]
    doc_ids = [got["metadatas"][i]["doc_id"] for i in order]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, vectors=vecs, doc_ids=np.array(doc_ids), texts=np.array(docs), ids=np.array(ids))
    print(json.dumps({"out": str(out), "n": len(ids), "dim": int(vecs.shape[1]),
                      "mb": round(out.stat().st_size / 1e6, 2)}, indent=2))


if __name__ == "__main__":
    main()
