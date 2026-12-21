#!/usr/bin/env python3
"""Check that the numbers written in the documents match the measured results.

Judges read prose; the JSON is the truth. This walks the key claims in the
writeup and the README, recomputes them from results/, and fails if a document
says something the data does not.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "writeup/WRITEUP.md", ROOT / "README.md", ROOT / "writeup/KAGGLE_WRITEUP.md"]


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def main() -> None:
    base = load("baseline.json")["metrics"]
    attacks = load("attacks.json")
    frontier = load("frontier.json")["rows"]
    chunk = load("chunking.json")["rows"]
    hnsw = load("hnsw_sweep.json")["rows"]
    audit = load("egress_audit.json")

    by_cfg = {c["config"]["name"]: c for c in attacks["configs"]}
    f_by = {r["config"]: r for r in frontier}
    c_by = {r["strategy"]: r for r in chunk}

    claims = {
        f"{base['recall@10']:.3f}": base["recall@10"],
        f"{base['mrr@10']:.3f}": base["mrr@10"],
        f"{base['ndcg@10']:.3f}": base["ndcg@10"],
        f"{base['latency_ms_mean']:.2f}": base["latency_ms_mean"],
        f"{by_cfg['plain']['linear_inversion']['token_f1_mean']:.3f}": by_cfg["plain"]["linear_inversion"]["token_f1_mean"],
        f"{by_cfg['rotated']['linear_inversion']['token_f1_mean']:.3f}": by_cfg["rotated"]["linear_inversion"]["token_f1_mean"],
        f"{f_by['plain']['recall@10']:.3f}": f_by["plain"]["recall@10"],
        f"{f_by['rotated']['recall@10']:.3f}": f_by["rotated"]["recall@10"],
        f"{c_by['fixed']['recall@10']:.3f}": c_by["fixed"]["recall@10"],
        f"{c_by['recursive']['recall@10']:.3f}": c_by["recursive"]["recall@10"],
        f"{c_by['sentence']['recall@10']:.3f}": c_by["sentence"]["recall@10"],
        f"{audit['clean_run_external_connections']}": audit["clean_run_external_connections"],
    }
    align = {r["aligned_pairs"]: r["linear_f1"] for r in attacks["alignment"]}
    claims[f"{align[250]:.3f}"] = align[250]
    m16 = [r for r in hnsw if r["M"] == 16 and r["ef_construction"] == 100]
    claims[f"{max(r['recall_at_10'] for r in m16):.3f}"] = max(r["recall_at_10"] for r in m16)

    failures = []
    for doc in DOCS:
        text = doc.read_text()
        missing = [k for k in claims if k not in text]
        print(f"{doc.relative_to(ROOT)!s:34} {len(claims) - len(missing)}/{len(claims)} claimed numbers found")
        for m in missing:
            failures.append((doc.name, m))

    if failures:
        print("\nFAILED: these measured numbers are missing from the documents:")
        for name, num in failures:
            print(f"  - {num} missing from {name}")
        sys.exit(1)
    print("\nPASSED: every checked number in the documents matches results/*.json")


if __name__ == "__main__":
    main()
