"""Fixtures: a tiny corpus and a stub embedder, so the suite needs no network."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vaultrag.corpus import build_corpus  # noqa: E402

RECORDS = [
    {"qid": "1", "question": "Does mitochondrial remodelling happen during programmed cell death in plants?",
     "contexts": ["Programmed cell death in the lace plant involves mitochondrial dynamics. "
                  "Mitochondria fragment and change membrane potential during cell death."]},
    {"qid": "2", "question": "What predicts mortality in patients with sepsis?",
     "contexts": ["High-risk sepsis patients had more severe complications and higher mortality "
                  "than low-risk patients in the cohort study."]},
    {"qid": "3", "question": "Do statins reduce delirium after cardiac surgery?",
     "contexts": ["Patients undergoing coronary artery bypass grafting were followed for delirium. "
                  "Statin use was not associated with a lower incidence of postoperative delirium."]},
    {"qid": "4", "question": "Is exercise effective for chronic low back pain?",
     "contexts": ["A randomised trial of supervised exercise for chronic low back pain found modest "
                  "improvement in function at twelve weeks."]},
]
DISTRACTORS = [
    "Photodynamic therapy uses a photosensitising agent and light to destroy tumour cells. "
    "The technique is used in dermatology and oncology.",
    "Antibiotic resistance in gram negative bacteria is driven by plasmid transfer between species. "
    "Surveillance programmes track resistance patterns in hospitals.",
    "Coral reef bleaching correlates with sea surface temperature anomalies. Reef recovery depends on "
    "larval supply and herbivore pressure.",
]


class StubEmbedder:
    """Deterministic, dependency-free stand-in for the ONNX model.

    The vectors are meaningless semantically, which is the point: these tests check
    the pipeline's behaviour, not the model's. The real model is exercised in the
    slow integration test.
    """

    def __init__(self, model_key: str = "stub", threads: int | None = None, dim: int = 64):
        self.key = model_key
        self.dim = dim
        self.spec = {"dim": dim}

    def embed(self, texts, batch_size: int = 32):
        out = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big")
            out.append(np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32))
        return np.asarray(out, dtype=np.float32)


@pytest.fixture
def records():
    return RECORDS


@pytest.fixture
def corpus(records):
    return build_corpus(records, strategy="recursive", size=40, extra_texts=DISTRACTORS)


@pytest.fixture
def stub_embedder(monkeypatch):
    monkeypatch.setattr("vaultrag.embed.Embedder", StubEmbedder)
    monkeypatch.setattr("vaultrag.attacks.GreedyInversion._embed",
                        lambda self, texts: StubEmbedder().embed(texts))
    return StubEmbedder


@pytest.fixture
def tmp_config(tmp_path, monkeypatch):
    """Point the package's paths at a temporary tree."""
    monkeypatch.setattr("vaultrag.config.CORPUS", tmp_path / "corpus")
    monkeypatch.setattr("vaultrag.config.DB", tmp_path / "db")
    monkeypatch.setattr("vaultrag.config.VECTORS", tmp_path / "vectors")
    monkeypatch.setattr("vaultrag.config.RESULTS", tmp_path / "results")
    monkeypatch.setattr("vaultrag.config.DIST", tmp_path / "dist")
    for p in ("corpus", "db", "vectors", "results", "dist"):
        (tmp_path / p).mkdir(parents=True, exist_ok=True)
    return tmp_path
