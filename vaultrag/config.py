"""Paths and defaults in one place, so nothing hardcodes a directory."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CORPUS = DATA / "corpus"
DB = DATA / "db"
VECTORS = DATA / "vectors"
RESULTS = ROOT / "results"
DIST = ROOT / "dist"
FIGURES = ROOT / "figures"

PUBMEDQA_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
DEFAULT_STRATEGY = "recursive"
DEFAULT_CHUNK_WORDS = 60
DEFAULT_KEY = "vaultrag-demo-key"
DEFAULT_DISTRACTORS = 1200


def db_path(model: str, strategy: str = DEFAULT_STRATEGY) -> Path:
    return DB / f"{model}_{strategy}"


def vectors_path(model: str, strategy: str = DEFAULT_STRATEGY) -> Path:
    return VECTORS / f"{model}_{strategy}.npz"


def corpus_path(strategy: str = DEFAULT_STRATEGY) -> Path:
    return CORPUS / strategy
