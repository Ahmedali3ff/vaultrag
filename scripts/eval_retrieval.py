#!/usr/bin/env python3
"""Measure retrieval quality and latency against the PubMedQA golden set."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag import index as vindex  # noqa: E402
from vaultrag.corpus import load_queries  # noqa: E402
from vaultrag.embed import DEFAULT_MODEL, Embedder  # noqa: E402
from vaultrag.metrics import aggregate  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1)))], 2) if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus/recursive")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--db", default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="0 = all queries")
    ap.add_argument("--ef-search", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    db_path = args.db or f"data/db/{args.model}_recursive"
    queries = load_queries(Path(args.corpus) / "queries.jsonl")
    if args.limit:
        queries = queries[: args.limit]

    cli = vindex.client(db_path)
    col = cli.get_collection("vault")
    emb = Embedder(args.model)

    qvecs = emb.embed([q["question"] for q in queries], batch_size=32)
    t0 = time.time()
    results = vindex.query(col, qvecs, k=args.k, ef_search=args.ef_search)
    elapsed = (time.time() - t0) * 1000.0

    rows, latencies = [], []
    for q, hits in zip(queries, results):
        docs, seen = [], set()
        for h in hits:
            d = h["metadata"]["doc_id"]
            if d not in seen:
                seen.add(d)
                docs.append(d)
        rows.append({"qid": q["qid"], "ranked_docs": docs, "gold_doc_ids": q["gold_doc_ids"]})
        latencies.append(elapsed / max(1, len(queries)))

    metrics = aggregate(rows, ks=(1, 5, 10))
    metrics.update(
        {
            "n_vectors": col.count(),
            "model": args.model,
            "chunk_strategy": Path(args.corpus).name,
            "ef_search": args.ef_search,
            "latency_ms_mean": round(elapsed / max(1, len(queries)), 2),
            "db_bytes": vindex.db_size_bytes(db_path),
        }
    )
    print(json.dumps(metrics, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"metrics": metrics, "rows": rows}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
