#!/usr/bin/env python3
"""HNSW parameter sweep: build cost, query latency, index size and recall.

Recall is measured against exact brute-force top-10 on the same vectors, so the
approximation error of the graph is isolated from retrieval quality.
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


def brute_force(q: np.ndarray, v: np.ndarray, k: int = 10) -> np.ndarray:
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    sims = qn @ vn.T
    return np.argpartition(-sims, k, axis=1)[:, :k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default="data/vectors/bge_small_recursive.npz")
    ap.add_argument("--out", default="results/hnsw_sweep.json")
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    d = np.load(args.vectors, allow_pickle=True)
    vecs, ids = d["vectors"], [str(i) for i in d["ids"]]
    rng = np.random.default_rng(3)
    qi = rng.choice(len(vecs), size=min(args.queries, len(vecs)), replace=False)
    qv = vecs[qi]
    exact = brute_force(qv, vecs, args.k)

    rows = []
    for m in (8, 16, 32):
        for efc in (100, 200):
            db = Path(f"/tmp/hnsw_sweep/m{m}_efc{efc}")
            if db.exists():
                shutil.rmtree(db)
            cli = vindex.client(db)
            t0 = time.time()
            col = vindex.create_collection(cli, "vault", {"max_neighbors": m, "ef_construction": efc})
            for i in range(0, len(vecs), 512):
                vindex.add_batch(col, ids[i : i + 512], vecs[i : i + 512],
                                 [""] * len(vecs[i : i + 512]),
                                 [{"doc_id": "x"} for _ in vecs[i : i + 512]])
            build_s = time.time() - t0
            for efs in (10, 50, 100, 200):
                t1 = time.time()
                res = vindex.query(col, qv, k=args.k, ef_search=efs)
                lat = (time.time() - t1) * 1000 / len(qv)
                id2i = {x: i for i, x in enumerate(ids)}
                rec = []
                for hits, gold in zip(res, exact):
                    got = {id2i[h["id"]] for h in hits}
                    rec.append(len(got & set(gold.tolist())) / args.k)
                rows.append({
                    "M": m, "ef_construction": efc, "ef_search": efs,
                    "build_seconds": round(build_s, 1),
                    "db_mb": round(vindex.db_size_bytes(db) / 1e6, 1),
                    "latency_ms": round(lat, 2),
                    "recall_at_10": round(float(np.mean(rec)), 4),
                })
                print(json.dumps(rows[-1]), flush=True)
            shutil.rmtree(db, ignore_errors=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"n_vectors": len(vecs), "rows": rows}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
