"""Embedding backends. Every model here is the same one Yankee AI ships.

The mapping matters: a collection imported into Yankee AI is only usable if its
vectors came from the embedding model the app will query it with, so we pin our
default to BGE Small, which is one of the three models Yankee supports natively.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

# key -> (fastembed model id, Yankee display name, Yankee slug, dim, size)
MODELS: Dict[str, Dict] = {
    "bge_small": {
        "fastembed": "BAAI/bge-small-en-v1.5",
        "yankee_name": "BGE Small (English)",
        "yankee_slug": "bge_sm",
        "dim": 384,
        "download_mb": 67,
    },
    "bge_base": {
        "fastembed": "BAAI/bge-base-en-v1.5",
        "yankee_name": "BGE Base (English)",
        "yankee_slug": "bge_base",
        "dim": 768,
        "download_mb": 220,
    },
    "multilingual": {
        "fastembed": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "yankee_name": "Multilingual MiniLM L12",
        "yankee_slug": "multilingual",
        "dim": 384,
        "download_mb": 118,
    },
}
DEFAULT_MODEL = "bge_small"


class Embedder:
    """Thin wrapper over fastembed (ONNX, CPU) with deterministic batching."""

    def __init__(self, model_key: str = DEFAULT_MODEL, threads: int | None = None):
        from fastembed import TextEmbedding

        if model_key not in MODELS:
            raise ValueError(f"unknown model {model_key}; choose from {sorted(MODELS)}")
        self.key = model_key
        self.spec = MODELS[model_key]
        if threads:
            os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        self._model = TextEmbedding(model_name=self.spec["fastembed"], threads=threads)

    @property
    def dim(self) -> int:
        return self.spec["dim"]

    def embed(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        vecs = list(self._model.embed(list(texts), batch_size=batch_size))
        return np.asarray(vecs, dtype=np.float32)
