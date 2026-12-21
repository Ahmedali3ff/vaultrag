#!/usr/bin/env python3
"""Cover image for the Kaggle Media Gallery (16:9, 1600x900)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BG, INK, ACCENT, MUTED = "#0b1016", "#e8eef5", "#2dd4bf", "#8b98a5"

fig = plt.figure(figsize=(16, 9), dpi=100)
fig.patch.set_facecolor(BG)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 9)

# left column: the message
ax.text(0.9, 7.55, "VaultRAG", fontsize=62, color=INK, fontweight="bold", va="center")
ax.text(0.92, 6.62, "What privacy actually costs in a local vector database",
        fontsize=21, color=MUTED, va="center")
ax.plot([0.92, 5.3], [5.95, 5.95], color=ACCENT, linewidth=3)

ax.text(0.92, 5.02, "26.6%", fontsize=50, color=MUTED, fontweight="bold", va="center")
ax.text(3.28, 5.02, "\u2192", fontsize=34, color=ACCENT, va="center")
ax.text(3.95, 5.02, "4.9%", fontsize=50, color=ACCENT, fontweight="bold", va="center")
ax.text(0.92, 4.22, "of a document's text recovered by an inversion attack,",
        fontsize=16, color=INK, va="center")
ax.text(0.92, 3.72, "at zero cost in retrieval quality", fontsize=16, color=INK, va="center")

ax.text(0.92, 2.72, "12,753 vectors  \u00b7  ChromaDB  \u00b7  BGE Small on CPU  \u00b7  0 external connections",
        fontsize=13.5, color=MUTED, va="center")
ax.text(0.92, 2.12, "Yankee AI integration:  POST /search Knowledge Library  +  raw Chroma import",
        fontsize=13.5, color=MUTED, va="center")

ax.text(0.92, 0.95, "6th World Championship in Data Science & AI  \u00b7  ISODS 2026/27",
        fontsize=13, color=ACCENT, va="center")
ax.text(0.92, 0.55, "Team Ai player  \u00b7  Healthcare & Life Sciences track", fontsize=13, color=MUTED, va="center")

# right column: the frontier, small and quiet
a = json.loads((ROOT / "results/attacks.json").read_text())
f = json.loads((ROOT / "results/frontier.json").read_text())
leak = {c["config"]["name"]: c["linear_inversion"]["token_f1_mean"] for c in a["configs"]}
rec = {r["config"]: r["recall@10"] for r in f["rows"]}
iax = fig.add_axes([0.605, 0.17, 0.335, 0.50])
iax.set_facecolor(BG)
for n, x in leak.items():
    if n in ("rot_noise_0.005", "rot_noise_0.01", "rot_int8"):
        continue
    best = n == "rotated"
    iax.scatter(x, rec[n], s=110 if best else 44, color=ACCENT if best else "#3b4a5a", zorder=3, edgecolor=BG)
iax.annotate("rotated", (leak["rotated"], rec["rotated"]), xytext=(10, -16),
             textcoords="offset points", color=ACCENT, fontsize=11, fontweight="bold")
iax.annotate("plain", (leak["plain"], rec["plain"]), xytext=(-46, -4),
             textcoords="offset points", color=MUTED, fontsize=11)
iax.set_xlabel("text recovered by inversion (lower is better)", color=MUTED, fontsize=9.5)
iax.set_ylabel("Recall@10", color=MUTED, fontsize=9.5)
iax.tick_params(colors=MUTED, labelsize=8.5)
for sp in iax.spines.values():
    sp.set_color("#243040")
iax.grid(alpha=0.12)
iax.set_title("privacy / utility frontier", color=MUTED, fontsize=10.5, loc="left", pad=8)

fig.savefig(ROOT / "figures/cover.png", facecolor=BG)
print("wrote figures/cover.png")
