#!/usr/bin/env python3
"""Embed the corpus and build a ChromaDB collection. Resumable by batch."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag import index as vindex  # noqa: E402
from vaultrag.corpus import load_chunks  # noqa: E402
from vaultrag.embed import DEFAULT_MODEL, Embedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus/recursive")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--db", default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-seconds", type=float, default=100.0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    db_path = args.db or f"data/db/{args.model}_recursive"
    chunks = load_chunks(Path(args.corpus) / "chunks.jsonl")
    state_path = Path(db_path) / "build_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": 0}

    cli = vindex.client(db_path)
    col = vindex.create_collection(cli, "vault")
    emb = Embedder(args.model, threads=args.threads)

    t0 = time.time()
    done = state["done"]
    if done >= len(chunks):
        print(json.dumps({"status": "already_complete", "n": len(chunks)}))
        return
    while done < len(chunks) and time.time() - t0 < args.max_seconds:
        batch = chunks[done : done + args.batch]
        vecs = emb.embed([c.text for c in batch], batch_size=args.batch)
        vindex.add_batch(
            col,
            ids=[c.chunk_id for c in batch],
            embeddings=vecs,
            documents=[c.text for c in batch],
            metadatas=[{"doc_id": c.doc_id, "chunk_index": c.index, "n_words": c.n_words} for c in batch],
        )
        done += len(batch)
        state["done"] = done
        state_path.write_text(json.dumps(state))
        rate = done / max(1e-6, time.time() - t0)
        print(f"{done}/{len(chunks)}  {rate:.1f} chunks/s", flush=True)

    report = {
        "n_vectors": col.count(),
        "n_expected": len(chunks),
        "db_bytes": vindex.db_size_bytes(db_path),
        "build_seconds_this_run": round(time.time() - t0, 1),
        "model": args.model,
        "db": db_path,
        "complete": col.count() >= len(chunks),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
