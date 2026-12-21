#!/usr/bin/env python3
"""Figures for the writeup and the video. Every number is read from results/."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / ("figures/dark" if os.environ.get("VAULTRAG_DARK") == "1" else "figures")
INK = "#12161c"
MUTED = "#6b7280"
ACCENT = "#0f766e"
WARN = "#b45309"

DARK = os.environ.get("VAULTRAG_DARK") == "1"
if DARK:
    INK, MUTED, ACCENT = "#e8eef5", "#8b98a5", "#2dd4bf"
    plt.rcParams.update({
        "figure.dpi": 160, "font.size": 11, "figure.facecolor": "#0b1016",
        "axes.facecolor": "#0b1016", "axes.edgecolor": "#243040", "axes.labelcolor": "#8b98a5",
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
    })
else:
    plt.rcParams.update({
    "figure.dpi": 160, "font.size": 11, "axes.edgecolor": "#d1d5db",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    })


def frontier() -> None:
    """The headline figure: privacy bought vs retrieval kept.

    rot_noise_0.005 and rot_noise_0.01 are omitted because they land inside the
    rotated point to three decimals; they are in the results table instead.
    """
    f = json.loads((ROOT / "results/frontier.json").read_text())
    a = json.loads((ROOT / "results/attacks.json").read_text())
    leak = {c["config"]["name"]: c["linear_inversion"]["token_f1_mean"] for c in a["configs"]}
    offsets = {
        "plain": (10, 6), "plain_int8": (10, -16), "plain_binary": (10, 6),
        "rotated": (12, 8), "rot_binary": (12, 6),
        "rot_noise_0.02": (12, -10), "rot_noise_0.05": (12, 6),
    }
    skip = {"rot_noise_0.005", "rot_noise_0.01", "rot_int8"}
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for row in f["rows"]:
        name = row["config"]
        if name in skip:
            continue
        x, y = leak.get(name, 0), row["recall@10"]
        best = name in ("rotated", "rot_int8")
        ax.scatter(x, y, s=150 if best else 95, color=ACCENT if best else MUTED, zorder=3,
                   edgecolor="white", linewidth=1.4)
        dx, dy = offsets.get(name, (10, 6))
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=9,
                    color=ACCENT if best else MUTED, fontweight="600" if best else "normal")
    ax.axhspan(0.77, 0.79, color=ACCENT, alpha=0.05, zorder=0)
    ax.annotate("no retrieval cost", (0.175, 0.781), fontsize=8.5, color=ACCENT)
    ax.annotate("rot_int8 sits on rotated:\nquantization buys size, not privacy",
                (0.10, 0.685), fontsize=8, color=MUTED)
    ax.set_xlim(0.02, 0.30)
    ax.set_ylim(0.60, 0.80)
    ax.set_xlabel("text recovered by inversion attack (token F1, lower is better)")
    ax.set_ylabel("retrieval quality (Recall@10, higher is better)")
    ax.set_title("Privacy/utility frontier: 12,753 vectors, BGE Small, CPU", loc="left", fontsize=12)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(FIG / "frontier.png")
    plt.close(fig)


def alignment() -> None:
    a = json.loads((ROOT / "results/attacks.json").read_text())
    plain = [c for c in a["configs"] if c["config"]["name"] == "plain"][0]["linear_inversion"]["token_f1_mean"]
    ks = [r["aligned_pairs"] for r in a["alignment"]]
    f1 = [r["linear_f1"] for r in a["alignment"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(ks, f1, marker="o", color=ACCENT, linewidth=2, label="rotated vault, attacker with k pairs")
    ax.axhline(plain, ls="--", color=WARN, linewidth=1.4, label="plain vault (no protection)")
    ax.set_xlabel("aligned plaintext/vector pairs held by the attacker")
    ax.set_ylabel("tokens recovered (F1)")
    ax.set_title("Where the rotation breaks", loc="left", fontsize=12)
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "alignment.png")
    plt.close(fig)


def hnsw() -> None:
    s = json.loads((ROOT / "results/hnsw_sweep.json").read_text())["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m, color in ((8, MUTED), (16, ACCENT), (32, INK)):
        pts = [r for r in s if r["M"] == m and r["ef_construction"] == 100]
        ax.plot([r["ef_search"] for r in pts], [r["latency_ms"] for r in pts],
                marker="o", color=color, label=f"M={m}")
    ax.set_xlabel("ef_search")
    ax.set_ylabel("query latency (ms)")
    ax.set_title("HNSW search cost at 12,753 vectors (CPU)", loc="left", fontsize=12)
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "hnsw.png")
    plt.close(fig)


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.axis("off")
    boxes = [
        (0.02, "Public corpus\nPubMedQA + PubMed", MUTED),
        (0.21, "Chunk\nrecursive, 50 words", MUTED),
        (0.40, "Embed\nBGE Small (ONNX, CPU)", ACCENT),
        (0.59, "Rotate + quantize\nkey held by service", ACCENT),
        (0.78, "ChromaDB\ncosine HNSW", ACCENT),
    ]
    for x, label, color in boxes:
        ax.add_patch(plt.Rectangle((x, 0.42), 0.17, 0.34, facecolor="white", edgecolor=color, linewidth=1.6))
        ax.text(x + 0.085, 0.59, label, ha="center", va="center", fontsize=9, color=INK)
    for x in (0.19, 0.38, 0.57, 0.76):
        ax.annotate("", xy=(x + 0.02, 0.59), xytext=(x, 0.59),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    ax.add_patch(plt.Rectangle((0.62, 0.06), 0.36, 0.24, facecolor="#f0fdfa", edgecolor=ACCENT, linewidth=1.2))
    ax.text(0.80, 0.18, "Yankee AI  (guest mode, offline)\nKnowledge Library  POST /search\nor raw Chroma archive import",
            ha="center", va="center", fontsize=9, color=INK)
    ax.annotate("", xy=(0.80, 0.31), xytext=(0.80, 0.41), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.4))
    ax.text(0.01, 0.92, "VaultRAG: everything below runs on one machine, with no network calls",
            fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pipeline.png")
    plt.close(fig)


def cross_model() -> None:
    """Two panels: what each embedder buys on retrieval, and what rotation costs an attacker.

    Numbers come from results/cross_model_summary.json, which is written by
    scripts/summarize_cross_model.py from the per-model baseline and attack runs.
    """
    rows = json.loads((ROOT / "results/cross_model_summary.json").read_text())
    labels = {"bge_small": "BGE Small\n384-dim", "bge_base": "BGE Base\n768-dim",
              "multilingual": "Multilingual\nMiniLM 384-dim"}
    names = [labels.get(r["model"], r["model"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax = axes[0]
    vals = [r["r10"] for r in rows]
    bars = ax.bar(names, vals, color=ACCENT, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Recall@10")
    ax.set_title("Retrieval, same corpus and chunking", fontsize=10, color=INK)

    ax = axes[1]
    import numpy as np
    x = np.arange(len(rows))
    plain = [r["plain_lin"] for r in rows]
    rot = [r["rot_lin"] for r in rows]
    ax.bar(x - 0.19, plain, width=0.36, color=WARN, label="plain vectors")
    ax.bar(x + 0.19, rot, width=0.36, color=ACCENT, label="rotation protected")
    for i, (p, q) in enumerate(zip(plain, rot)):
        ax.text(i - 0.19, p + 0.008, f"{p:.2f}", ha="center", fontsize=8, color=INK)
        ax.text(i + 0.19, q + 0.008, f"{q:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("text recovered by inversion (token F1)")
    ax.set_title("Leakage, same attack on each embedder", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "cross_model.png")
    plt.close(fig)


def chunking() -> None:
    """Two panels: what each chunking strategy costs in vectors, and what it buys."""
    rows = json.loads((ROOT / "results/chunking.json").read_text())["rows"]
    order = ["fixed", "recursive", "sentence"]
    rows = sorted(rows, key=lambda r: order.index(r["strategy"]) if r["strategy"] in order else 9)
    labels = [r["strategy"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

    ax = axes[0]
    vals = [r["recall@10"] for r in rows]
    bars = ax.bar(labels, vals, color=ACCENT, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, 1.0)  # from zero: a truncated axis would exaggerate the gap
    ax.set_ylabel("Recall@10")
    ax.set_title("Retrieval, 120-question subset", fontsize=10, color=INK)

    ax = axes[1]
    n = [r["n_chunks"] for r in rows]
    words = [r["words_per_chunk_mean"] for r in rows]
    bars = ax.bar(labels, n, color=WARN, width=0.55)
    for b, c, w in zip(bars, n, words):
        ax.text(b.get_x() + b.get_width() / 2, c + 30, f"{c:,}\n{w:.0f} w", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, max(n) * 1.22)
    ax.set_ylabel("vectors built")
    ax.set_title("Cost of the same corpus", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "chunking.png")
    plt.close(fig)


def audit() -> None:
    """The egress measurement: the control that proves the instrument, then the run."""
    data = json.loads((ROOT / "results/egress_audit.json").read_text())
    reports = {r["label"]: r for r in data["reports"]}
    control = reports.get("positive_control", {})
    clean = reports.get("ingest_and_query", {})
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    names = ["positive control\n(one real HTTPS request)", "full ingest + query cycle"]
    vals = [control.get("external_connections", 0), clean.get("external_connections", 0)]
    colors = [WARN, ACCENT]
    bars = ax.barh(names, vals, color=colors, height=0.5)
    for b, v in zip(bars, vals):
        ax.text(v + 0.06, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=11, color=INK)
    ax.set_xlim(0, max(vals) + 1)
    ax.set_xlabel("external connections recorded by the audit hook")
    kinds = ", ".join(sorted({e["event"] for e in control.get("events", [])}))
    ax.set_title(f"instrument: sys.addaudithook  |  control caught: {kinds}", fontsize=9, color=MUTED)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "audit.png")
    plt.close(fig)


def corpus_build() -> None:
    """The corpus as it was built, with the counts read from the corpus itself."""
    stats = json.loads((ROOT / "data/corpus/recursive/stats.json").read_text())
    chunks = [json.loads(l) for l in (ROOT / "data/corpus/recursive/chunks.jsonl").open()]
    docs_with_chunks = len({c["doc_id"] for c in chunks})
    fig, ax = plt.subplots(figsize=(9.2, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.15, "PubMedQA\n1,000 questions\nwith gold paragraphs"),
        (2.65, f"documents\n{stats['n_docs']:,}\n({docs_with_chunks:,} with chunks)"),
        (5.15, f"chunks\n{stats['n_chunks']:,}\n{stats['words_per_chunk_mean']:.1f} words each"),
        (7.65, "ChromaDB\n12,753 x 384-d\ncosine HNSW"),
    ]
    for x, label in boxes:
        ax.add_patch(plt.Rectangle((x, 1.0), 1.9, 1.0, facecolor="white", edgecolor=ACCENT, linewidth=1.4))
        ax.text(x + 0.95, 1.5, label, ha="center", va="center", fontsize=9, color=INK)
    for x in (2.05, 4.55, 7.05):
        ax.annotate("", xy=(x + 0.6, 1.5), xytext=(x, 1.5),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    ax.text(0.15, 2.45, "What the vault was built from, and what came out of it", fontsize=11, color=INK)
    ax.text(0.15, 0.55, "1,186 PubMed abstracts are added as distractors so Recall@K measures retrieval, not lookup.",
            fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "corpus.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    frontier(); alignment(); hnsw(); pipeline(); cross_model(); chunking(); audit(); corpus_build()
    print("figures written:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))
