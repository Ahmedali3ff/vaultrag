"""ChromaDB collection build, query and introspection.

Every knob the competition asks about lives here: chunking upstream, embedding
selection in embed.py, and HNSW construction/search parameters below.
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

import chromadb
from chromadb.config import Settings

DEFAULT_HNSW = {"space": "cosine", "max_neighbors": 16, "ef_construction": 100, "ef_search": 100}


@dataclass
class BuildReport:
    n_vectors: int
    build_seconds: float
    db_bytes: int
    hnsw: Dict


def client(db_path: str | Path) -> "chromadb.ClientAPI":
    db = Path(db_path).expanduser().resolve()
    db.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(db),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def create_collection(cli, name: str, hnsw: Dict | None = None):
    cfg = dict(DEFAULT_HNSW)
    cfg.update(hnsw or {})
    return cli.get_or_create_collection(
        name=name,
        configuration={"hnsw": cfg},
        metadata={"hnsw:space": cfg["space"], "vaultrag:hnsw": str(cfg)},
    )


def add_batch(col, ids: Sequence[str], embeddings: np.ndarray, documents: Sequence[str], metadatas: Sequence[Dict]):
    col.add(
        ids=list(ids),
        embeddings=[e.tolist() for e in embeddings],
        documents=list(documents),
        metadatas=list(metadatas),
    )


def query(col, query_embeddings: np.ndarray, k: int, ef_search: int | None = None) -> List[List[Dict]]:
    if ef_search is not None:
        try:
            col.modify(configuration={"hnsw": {"ef_search": ef_search}})
        except Exception:
            pass
    res = col.query(
        query_embeddings=[q.tolist() for q in query_embeddings],
        n_results=k,
        include=["distances", "metadatas"],
    )
    out = []
    for ids, dists, metas in zip(res["ids"], res["distances"], res["metadatas"]):
        out.append([{"id": i, "distance": d, "metadata": m} for i, d, m in zip(ids, dists, metas)])
    return out


def db_size_bytes(db_path: str | Path) -> int:
    return sum(p.stat().st_size for p in Path(db_path).rglob("*") if p.is_file())


def copy_db(src: str | Path, dst: str | Path) -> None:
    """Copy a Chroma database directory (used to snapshot a built index)."""
    if Path(dst).exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
