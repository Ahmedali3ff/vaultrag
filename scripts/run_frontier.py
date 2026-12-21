#!/usr/bin/env python3
"""The privacy/utility frontier: what each protection config costs in retrieval.

For every config we rebuild the collection from the cached base vectors, apply the
same transform to the queries, and measure the retrieval metrics from
eval_retrieval. Paired with results/attacks.json this gives the trade-off curve
the writeup is built around.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag import index as vindex  # noqa: E402
from vaultrag.corpus import load_queries  # noqa: E402
from vaultrag.embed import DEFAULT_MODEL, Embedder  # noqa: E402
from vaultrag.metrics import aggregate  # noqa: E402
from vaultrag.privacy import CONFIGS, protect, protect_query  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default="data/vectors/bge_small_recursive.npz")
    ap.add_argument("--corpus", default="data/corpus/recursive")
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--key", default="vaultrag-demo-key")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/frontier.json")
    args = ap.parse_args()

    d = np.load(args.vectors, allow_pickle=True)
    vecs, ids, doc_ids = d["vectors"], [str(i) for i in d["ids"]], [str(x) for x in d["doc_ids"]]
    queries = load_queries(Path(args.corpus) / "queries.jsonl")[: args.queries]

    qcache = Path("data/vectors/query_vectors.npz")
    if qcache.exists() and int(np.load(qcache)["n"]) >= len(queries):
        qv = np.load(qcache)["vectors"][: len(queries)]
    else:
        emb = Embedder(args.model)
        qv = emb.embed([q["question"] for q in queries], batch_size=32)
        qcache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(qcache, vectors=qv, n=len(queries))

    rows = []
    for cfg in CONFIGS:
        db = Path(f"/tmp/frontier/{cfg.name}")
        if db.exists():
            shutil.rmtree(db)
        cli = vindex.client(db)
        col = vindex.create_collection(cli, "vault")
        pv = protect(vecs, cfg, args.key, seed=0)
        t0 = time.time()
        for i in range(0, len(pv), 512):
            vindex.add_batch(col, ids[i : i + 512], pv[i : i + 512], [""] * len(pv[i : i + 512]),
                             [{"doc_id": d_} for d_ in doc_ids[i : i + 512]])
        build_s = time.time() - t0
        pq = protect_query(qv, cfg, args.key) if cfg.rotate else qv
        t1 = time.time()
        res = vindex.query(col, pq, k=args.k)
        lat = (time.time() - t1) * 1000 / len(pq)
        rows_q = []
        for q, hits in zip(queries, res):
            seen, docs = set(), []
            for h in hits:
                dd = h["metadata"]["doc_id"]
                if dd not in seen:
                    seen.add(dd)
                    docs.append(dd)
            rows_q.append({"qid": q["qid"], "ranked_docs": docs, "gold_doc_ids": q["gold_doc_ids"]})
        m = aggregate(rows_q, ks=(1, 5, 10))
        m.update({"config": cfg.name, "latency_ms": round(lat, 2), "build_seconds": round(build_s, 1),
                  "db_mb": round(vindex.db_size_bytes(db) / 1e6, 1)})
        rows.append(m)
        print(json.dumps({k: m[k] for k in ("config", "recall@10", "mrr@10", "ndcg@10", "latency_ms", "db_mb")}), flush=True)
        shutil.rmtree(db, ignore_errors=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"n_queries": len(queries), "n_vectors": len(vecs), "rows": rows}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
