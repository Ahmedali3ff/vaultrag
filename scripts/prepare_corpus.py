#!/usr/bin/env python3
"""Build the retrieval corpus and golden set from PubMedQA."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag.corpus import build_corpus, load_pubmedqa, save_corpus  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubmedqa", default="data/raw/ori_pqal.json")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--strategy", default="recursive", choices=["recursive", "fixed", "sentence"])
    ap.add_argument("--size", type=int, default=120, help="target words per chunk")
    ap.add_argument("--overlap", type=int, default=1, help="sentences of overlap (recursive)")
    ap.add_argument("--distractors", default="", help="JSON file of extra documents (PubMed abstracts)")
    args = ap.parse_args()

    records = load_pubmedqa(args.pubmedqa)
    extra = []
    if args.distractors:
        import json as _json
        extra = [r["text"] for r in _json.loads(Path(args.distractors).read_text(encoding="utf-8"))]
    corpus = build_corpus(
        records, strategy=args.strategy, size=args.size, overlap=args.overlap, extra_texts=extra
    )
    out = Path(args.out) / args.strategy
    save_corpus(corpus, out)
    print(json.dumps(corpus.stats, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
