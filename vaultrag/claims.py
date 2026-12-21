"""Cross-check the numbers written in the documents against results/*.json.

Judges read prose; the JSON is the measurement. This module is the only thing that
decides whether a document is allowed to claim a number, so it is importable and
testable rather than a script that prints and exits.
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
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


def f3(value: float) -> str:
    """Three decimals, rounding half up the way a person reading the table would.

    Binary floats round 0.0885 down to 0.088; the measurement is 0.0885, and a
    reader would call that 0.089. The gate has to round the way the document does.
    """
    return str(Decimal(repr(float(value))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


CROSS_MODEL_ROWS = {"BGE Base": "bge_base", "BGE Small": "bge_small",
                    "Multilingual MiniLM": "multilingual"}


def check_cross_model(root: Path, docs: Tuple[str, ...] = DEFAULT_DOCS) -> List[Tuple[str, str]]:
    """Check any cross-model table against the raw per-model results files.

    A document that prints the table must print the measured values in it, so a
    stale table (an earlier run, or a hand-edited number) fails here instead of
    reaching a judge. Documents without the table are skipped.
    """
    rows = {}
    for model in CROSS_MODEL_ROWS.values():
        base = root / f"results/baseline_sub_{model}.json"
        att = root / f"results/attacks_sub_{model}.json"
        if not (base.exists() and att.exists()):
            continue
        m = json.loads(base.read_text())["metrics"]
        cfg = {c["config"]["name"]: c for c in json.loads(att.read_text())["configs"]}
        rot = [c for name, c in cfg.items() if name.startswith("rot")]
        rows[model] = {
            "r10": m["recall@10"], "mrr": m["mrr@10"],
            "plain_lin": cfg["plain"]["linear_inversion"]["token_f1_mean"],
            "rot_lin": cfg["rotated"]["linear_inversion"]["token_f1_mean"],
            "rot_worst": max(c["linear_inversion"]["token_f1_mean"] for c in rot),
        }
    failures = []
    for doc in docs:
        path = root / doc
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
            if not cells:
                continue
            model = rows.get(CROSS_MODEL_ROWS.get(cells[0], ""))
            if model is None:
                continue
            expected = [f3(model["r10"]), f3(model["mrr"]),
                        f3(model["plain_lin"]), f3(model["rot_lin"]),
                        f3(model["rot_worst"])]
            for want in expected:
                if want not in cells:
                    failures.append((doc, f"cross-model row {cells[0]}: {want}"))
    return failures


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
    return failures + check_cross_model(root, docs)
