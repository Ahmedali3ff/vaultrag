#!/usr/bin/env python3
"""Chunking strategy comparison on a fixed, scoped slice of the corpus.

Re-embedding the whole corpus per strategy is the expensive part, so this runs on
a declared subset (150 questions plus 200 distractor abstracts) and says so in
the results file. The point is the ordering between strategies, not the absolute
numbers, which come from the full corpus elsewhere.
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
from vaultrag.corpus import build_corpus, load_pubmedqa  # noqa: E402
from vaultrag.embed import DEFAULT_MODEL, Embedder  # noqa: E402
from vaultrag.metrics import aggregate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubmedqa", default="data/raw/ori_pqal.json")
    ap.add_argument("--distractors", default="data/raw/pubmed_distractors_1200.json")
    ap.add_argument("--questions", type=int, default=150)
    ap.add_argument("--distractor-docs", type=int, default=200)
    ap.add_argument("--size", type=int, default=60)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="results/chunking.json")
    args = ap.parse_args()

    records = load_pubmedqa(args.pubmedqa)[: args.questions]
    extra = [r["text"] for r in json.loads(Path(args.distractors).read_text())][: args.distractor_docs]
    emb = Embedder(args.model)
    out_path = Path(args.out)
    rows = json.loads(out_path.read_text())["rows"] if out_path.exists() else []
    done = {r["strategy"] for r in rows}

    for strategy in ("fixed", "recursive", "sentence"):
        if strategy in done:
            print(f"skip {strategy} (cached)", flush=True)
            continue
        corpus = build_corpus(records, strategy=strategy, size=args.size, overlap=1, extra_texts=extra)
        db = Path(f"/tmp/chunk_cmp/{strategy}")
        if db.exists():
            shutil.rmtree(db)
        cli = vindex.client(db)
        col = vindex.create_collection(cli, "vault")
        t0 = time.time()
        vecs = emb.embed([c.text for c in corpus.chunks], batch_size=32)
        for i in range(0, len(vecs), 512):
            b = corpus.chunks[i : i + 512]
            vindex.add_batch(col, [c.chunk_id for c in b], vecs[i : i + 512], [c.text for c in b],
                             [{"doc_id": c.doc_id} for c in b])
        build_s = time.time() - t0
        qv = emb.embed([q["question"] for q in corpus.queries], batch_size=32)
        res = vindex.query(col, qv, k=10)
        rows_q = []
        for q, hits in zip(corpus.queries, res):
            seen, docs = set(), []
            for h in hits:
                d = h["metadata"]["doc_id"]
                if d not in seen:
                    seen.add(d); docs.append(d)
            rows_q.append({"qid": q["qid"], "ranked_docs": docs, "gold_doc_ids": q["gold_doc_ids"]})
        m = aggregate(rows_q, ks=(1, 5, 10))
        m.update({"strategy": strategy, "target_words": args.size, **corpus.stats,
                  "embed_and_build_seconds": round(build_s, 1)})
        rows.append(m)
        print(json.dumps({k: m[k] for k in ("strategy", "n_chunks", "words_per_chunk_mean", "recall@10", "mrr@10")}), flush=True)
        shutil.rmtree(db, ignore_errors=True)
        rows.append(m)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"scope": {"questions": args.questions, "distractor_docs": args.distractor_docs,
                                                  "note": "subset, for strategy comparison only"}, "rows": rows}, indent=2))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"scope": {"questions": args.questions, "distractor_docs": args.distractor_docs,
                                                    "note": "subset, for strategy comparison only"}, "rows": rows}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
