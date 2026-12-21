#!/usr/bin/env python3
"""Collapse the per-model runs into results/cross_model_summary.json.

Reads results/baseline_sub_<model>.json and results/attacks_sub_<model>.json for
every model that has both, and writes one row per model. Nothing is computed
here that was not measured: every field is copied from a results file, so the
summary can always be re-derived from the raw runs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["bge_small", "bge_base", "multilingual"]


def main() -> int:
    rows = []
    for model in MODELS:
        base = ROOT / f"results/baseline_sub_{model}.json"
        att = ROOT / f"results/attacks_sub_{model}.json"
        if not (base.exists() and att.exists()):
            print(f"skip {model}: missing {base.name if not base.exists() else att.name}")
            continue
        m = json.loads(base.read_text())["metrics"]
        a = json.loads(att.read_text())
        cfg = {c["config"]["name"]: c for c in a["configs"]}
        rot_keys = [k for k in cfg if k.startswith("rot")]
        rows.append({
            "model": model,
            "dim": m.get("dim"),
            "n_vectors": m["n_vectors"],
            "n_queries": m["n_queries"],
            "r10": round(m["recall@10"], 4),
            "mrr": round(m["mrr@10"], 4),
            "ndcg": round(m["ndcg@10"], 4),
            "ms": round(m["latency_ms_mean"], 3),
            "plain_lin": round(cfg["plain"]["linear_inversion"]["token_f1_mean"], 4),
            "plain_dict": round(cfg["plain"]["dictionary"]["token_f1_mean"], 4),
            "rot_lin": round(cfg["rotated"]["linear_inversion"]["token_f1_mean"], 4),
            "rot_dict": round(cfg["rotated"]["dictionary"]["token_f1_mean"], 4),
            "rot_worst": round(max(cfg[k]["linear_inversion"]["token_f1_mean"] for k in rot_keys), 4),
            "greedy_plain": cfg["plain"]["greedy"]["token_f1_mean"],
            "greedy_rot_applicable": cfg["rotated"]["greedy"]["applicable"],
            "greedy_upper": a.get("greedy_upper_bound", {}).get("token_f1_mean"),
            "align250": [x["linear_f1"] for x in a["alignment"] if x["aligned_pairs"] == 250][0],
        })
    out = ROOT / "results/cross_model_summary.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)} with {len(rows)} models")
    for r in rows:
        print(f"  {r['model']:13} R@10 {r['r10']:.3f}  leak {r['plain_lin']:.3f} -> {r['rot_lin']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
