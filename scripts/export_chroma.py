#!/usr/bin/env python3
"""Package the vault for Yankee AI: a raw Chroma archive plus a manifest.

Yankee AI's Collections > Import accepts a standalone ChromaDB database
(chroma.sqlite3). This writes exactly that, zipped, with a manifest naming the
embedding model so the importer knows which model to select.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag.embed import MODELS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/db/bge_small_recursive")
    ap.add_argument("--model", default="bge_small")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--name", default="vaultrag_chroma_bge_small")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = MODELS[args.model]
    manifest = {
        "name": "VaultRAG local vault",
        "format": "chromadb persistent directory (raw archive)",
        "collection": "vault",
        "embedding_model_yankee_name": spec["yankee_name"],
        "embedding_model_fastembed_id": spec["fastembed"],
        "embedding_dim": spec["dim"],
        "distance": "cosine",
        "import_instructions": (
            "Yankee AI > My Files > Collections > Import, then pick the collection; "
            f"select '{spec['yankee_name']}' as its embedding model before chatting."
        ),
    }
    (out / f"{args.name}_manifest.json").write_text(json.dumps(manifest, indent=2))

    zip_path = out / f"{args.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(Path(args.db).rglob("*")):
            if p.is_file() and p.name != "build_state.json":
                z.write(p, arcname=str(Path("vaultrag_chroma") / p.relative_to(args.db)))
        z.writestr("vaultrag_chroma/manifest.json", json.dumps(manifest, indent=2))
    size = zip_path.stat().st_size
    print(json.dumps({"zip": str(zip_path), "mb": round(size / 1e6, 2), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
