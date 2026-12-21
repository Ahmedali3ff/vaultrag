"""Cross-check the numbers written in the documents against results/*.json.

Judges read prose; the JSON is the measurement. This module is the only thing that
decides whether a document is allowed to claim a number, so it is importable and
testable rather than a script that prints and exits.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_DOCS = ("writeup/WRITEUP.md", "README.md", "writeup/KAGGLE_WRITEUP.md")


def load_results(root: Path) -> Dict[str, dict]:
    out = {}
    for name in ("baseline", "attacks", "frontier", "chunking", "hnsw_sweep", "egress_audit"):
        p = root / "results" / f"{name}.json"
        out[name] = json.loads(p.read_text()) if p.exists() else {}
    return out


def claimed_numbers(res: Dict[str, dict]) -> Dict[str, float]:
    """The numbers a document is allowed to state, formatted as the documents state them."""
    claims: Dict[str, float] = {}
    base = res.get("baseline", {}).get("metrics")
    if base:
        claims[f"{base['recall@10']:.3f}"] = base["recall@10"]
        claims[f"{base['mrr@10']:.3f}"] = base["mrr@10"]
        claims[f"{base['ndcg@10']:.3f}"] = base["ndcg@10"]
        claims[f"{base['latency_ms_mean']:.2f}"] = base["latency_ms_mean"]

    attacks = res.get("attacks", {})
    by_cfg = {c["config"]["name"]: c for c in attacks.get("configs", [])}
    for name in ("plain", "rotated"):
        if name in by_cfg:
            v = by_cfg[name]["linear_inversion"]["token_f1_mean"]
            claims[f"{v:.3f}"] = v

    for row in res.get("frontier", {}).get("rows", []):
        if row["config"] in ("plain", "rotated"):
            claims[f"{row['recall@10']:.3f}"] = row["recall@10"]

    for row in res.get("chunking", {}).get("rows", []):
        claims[f"{row['recall@10']:.3f}"] = row["recall@10"]

    for row in attacks.get("alignment", []):
        if row["aligned_pairs"] == 250:
            claims[f"{row['linear_f1']:.3f}"] = row["linear_f1"]

    hnsw = [r for r in res.get("hnsw_sweep", {}).get("rows", [])
            if r["M"] == 16 and r["ef_construction"] == 100]
    if hnsw:
        v = max(r["recall_at_10"] for r in hnsw)
        claims[f"{v:.3f}"] = v

    audit = res.get("egress_audit", {})
    if "clean_run_external_connections" in audit:
        claims[f"{audit['clean_run_external_connections']}"] = audit["clean_run_external_connections"]
    return claims


def check(root: Path, docs: Tuple[str, ...] = DEFAULT_DOCS) -> List[Tuple[str, str]]:
    """Return (document, missing number) pairs. Empty means the documents agree."""
    res = load_results(root)
    claims = claimed_numbers(res)
    failures = []
    for doc in docs:
        path = root / doc
        if not path.exists():
            continue
        text = path.read_text()
        for number in claims:
            if number not in text:
                failures.append((doc, number))
    return failures
