#!/usr/bin/env python3
"""Egress audit: prove the ingest and query path never reaches the network.

Two runs are recorded. The positive control makes one real outbound call so the
report proves the instrument works. The measured run does a full ingest-and-query
cycle with the audit installed and reports zero external connections.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag import audit as vaudit  # noqa: E402
from vaultrag import index as vindex  # noqa: E402
from vaultrag.corpus import load_chunks  # noqa: E402
from vaultrag.embed import Embedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/db/bge_small_recursive")
    ap.add_argument("--corpus", default="data/corpus/recursive")
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--out", default="results/egress_audit.json")
    ap.add_argument("--skip-control", action="store_true")
    args = ap.parse_args()

    reports = []
    if not args.skip_control:
        reports.append(vaudit.positive_control())

    audit = vaudit.EgressAudit().install()
    emb = Embedder("bge_small")
    chunks = load_chunks(Path(args.corpus) / "chunks.jsonl")[:32]
    tmp = Path("/tmp/vaultrag_audit_db")
    cli = vindex.client(tmp)
    col = vindex.create_collection(cli, "audit")
    vecs = emb.embed([c.text for c in chunks], batch_size=16)
    vindex.add_batch(col, [c.chunk_id for c in chunks], vecs, [c.text for c in chunks],
                     [{"doc_id": c.doc_id} for c in chunks])
    for q in ["does mitochondria change during cell death", "what predicts mortality in sepsis"][: args.queries]:
        qv = emb.embed([q], batch_size=1)
        vindex.query(col, qv, k=5)
    reports.append(audit.report("ingest_and_query"))

    out = {"instrument": "sys.addaudithook", "reports": reports,
           "clean_run_external_connections": reports[-1]["external_connections"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("clean_run_external_connections",)}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
