#!/usr/bin/env python3
"""Render the video slides (1920x1080) and expose their text boxes for checking.

Every text artist is registered on the slide object so scripts/check_slides.py can
measure it against the safe area and compute its real contrast against the pixels
behind it. Slides are built, not hand-placed, for exactly that reason.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video/slides"
BG, INK, ACCENT, MUTED = "#0b1016", "#e8eef5", "#2dd4bf", "#8b98a5"
W_IN, H_IN, DPI = 19.2, 10.8, 100
PX_W, PX_H = int(W_IN * DPI), int(H_IN * DPI)


@dataclass
class Slide:
    name: str
    fig: object
    texts: list = field(default_factory=list)   # (artist, min_ratio)
    images: list = field(default_factory=list)  # image array


def canvas() -> tuple:
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 16); ax.set_ylim(0, 9)
    return fig, ax


def fit_size(ax, text, max_units, start, minimum=20):
    """Shrink a font size until the text fits inside max_units of slide width."""
    size = start
    while size > minimum:
        t = ax.text(0, 0, text, fontsize=size, alpha=0)
        ax.figure.canvas.draw()
        w = t.get_window_extent().width / DPI  # inches == slide units at 16:9
        t.remove()
        if w <= max_units:
            return size
        size -= 2
    return minimum


def text_slide(slide, kicker, headline, lines, size=44):
    fig, ax = canvas()
    slide.fig = fig
    slide.texts.append((ax.text(1.0, 7.9, kicker.upper(), fontsize=15, color=ACCENT), 4.5))
    slide.texts.append((ax.text(1.0, 6.7, headline, fontsize=size, color=INK, fontweight="bold", va="center"), 3.0))
    y = 5.0
    for ln in lines:
        slide.texts.append((ax.text(1.0, y, ln, fontsize=22, color=MUTED, va="center"), 4.5))
        y -= 0.95


def stat_slide(slide, kicker, big, caption):
    fig, ax = canvas()
    slide.fig = fig
    slide.texts.append((ax.text(1.0, 7.6, kicker.upper(), fontsize=15, color=ACCENT), 4.5))
    size = fit_size(ax, big, max_units=13.6, start=104)
    slide.texts.append((ax.text(1.0, 5.2, big, fontsize=size, color=INK, fontweight="bold", va="center"), 3.0))
    y = 3.0
    for ln in caption.split("\n"):
        slide.texts.append((ax.text(1.0, y, ln, fontsize=22, color=MUTED, va="center"), 4.5))
        y -= 0.8


def figure_slide(slide, kicker, headline, image, note=None):
    fig, ax = canvas()
    slide.fig = fig
    slide.texts.append((ax.text(1.0, 8.35, kicker.upper(), fontsize=15, color=ACCENT), 4.5))
    slide.texts.append((ax.text(1.0, 7.45, headline, fontsize=36, color=INK, fontweight="bold", va="center"), 3.0))
    img = imread(ROOT / image)
    h, w = img.shape[:2]
    box_w, box_h = 13.4, 5.2
    scale = min(box_w / w, box_h / h)
    dw, dh = w * scale, h * scale
    iax = fig.add_axes([(16 - dw) / 2 / 16, (1.7 + (box_h - dh) / 2) / 9, dw / 16, dh / 9])
    iax.imshow(img); iax.axis("off")
    slide.images.append(img)
    if note:
        slide.texts.append((ax.text(1.0, 0.9, note, fontsize=17, color=MUTED), 4.5))


def architecture_slide(slide):
    """Drawn on the slide canvas, not pasted as an image, so every label is checked."""
    fig, ax = canvas()
    slide.fig = fig
    slide.texts.append((ax.text(1.0, 8.2, "ARCHITECTURE", fontsize=15, color=ACCENT), 4.5))
    slide.texts.append((ax.text(1.0, 7.3, "One machine, no network boundary",
                                fontsize=38, color=INK, fontweight="bold", va="center"), 3.0))

    stages = [("Public corpus", "PubMedQA + PubMed"), ("Chunk", "recursive, 50 words"),
              ("Embed", "BGE Small, CPU"), ("Rotate + quantize", "key held by the service"),
              ("ChromaDB", "cosine HNSW")]
    x0, y0, bw, bh, gap = 0.85, 4.05, 2.62, 1.5, 0.32
    for i, (title, sub) in enumerate(stages):
        x = x0 + i * (bw + gap)
        ax.add_patch(Rectangle((x, y0), bw, bh, facecolor="#111a22", edgecolor=ACCENT, linewidth=1.6))
        slide.texts.append((ax.text(x + bw / 2, y0 + bh * 0.66, title, ha="center", va="center",
                                    fontsize=15, color=INK, fontweight="bold"), 4.5))
        slide.texts.append((ax.text(x + bw / 2, y0 + bh * 0.30, sub, ha="center", va="center",
                                    fontsize=12.5, color=MUTED), 4.5))
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + bw + 0.04, y0 + bh / 2), (x + bw + gap - 0.04, y0 + bh / 2),
                                         arrowstyle="-|>", mutation_scale=14, color=MUTED, linewidth=1.4))

    bx, by, bw2, bh2 = 5.3, 1.35, 9.5, 1.5
    ax.add_patch(Rectangle((bx, by), bw2, bh2, facecolor="#0f2b28", edgecolor=ACCENT, linewidth=1.4))
    slide.texts.append((ax.text(bx + bw2 / 2, by + bh2 * 0.68, "Yankee AI  (guest mode, offline)",
                                ha="center", va="center", fontsize=15, color=INK, fontweight="bold"), 4.5))
    slide.texts.append((ax.text(bx + bw2 / 2, by + bh2 * 0.28,
                                "Knowledge Library  POST /search      or      raw Chroma archive import",
                                ha="center", va="center", fontsize=12.5, color=MUTED), 4.5))
    ax.add_patch(FancyArrowPatch((13.9, y0 - 0.05), (13.9, by + bh2 + 0.05),
                                 arrowstyle="-|>", mutation_scale=14, color=ACCENT, linewidth=1.4))
    slide.texts.append((ax.text(1.0, 0.62, "Nothing in this picture crosses a network boundary.",
                                fontsize=16, color=MUTED), 4.5))


def build() -> list[Slide]:
    f = json.loads((ROOT / "results/frontier.json").read_text())
    base = json.loads((ROOT / "results/baseline.json").read_text())["metrics"]

    s1 = Slide("s1", None)
    text_slide(s1, "VaultRAG / ISODS 2026", "Every private AI says your data stays local.",
               ["Almost none of them measure it.", "This one attacks its own database to check."], size=42)

    s2 = Slide("s2", None)
    text_slide(s2, "the problem", "Two claims hide inside \u201cstays local\u201d",
               ["1.  nothing leaves the machine  \u2014 testable, rarely tested",
                "2.  the file on disk is not the documents  \u2014 usually false"], size=40)

    s3 = Slide("s3", None); architecture_slide(s3)

    s4 = Slide("s4", None)
    stat_slide(s4, "corpus", "4,534 documents",
               "3,348 gold paragraphs from PubMedQA  +  1,186 PubMed abstracts as distractors\n12,753 chunks, about 50 words each")

    s5 = Slide("s5", None)
    text_slide(s5, "embedding and index", "BGE Small, 384 dimensions, CPU only",
               ["one of the three embedding models Yankee AI ships, so exports are queryable",
                "ChromaDB 1.5.9, cosine HNSW, 59.5 MB on disk"], size=38)

    s6 = Slide("s6", None)
    stat_slide(s6, "retrieval baseline", f"Recall@10 {base['recall@10']:.3f}",
               f"MRR@10 {base['mrr@10']:.3f}   \u00b7   NDCG@10 {base['ndcg@10']:.3f}   \u00b7   {base['latency_ms_mean']:.2f} ms per query")

    s7 = Slide("s7", None)
    figure_slide(s7, "the attack", "A plain vault gives back 26.6% of the text",
                 "figures/dark/frontier.png",
                 note="rotation: 26.6% \u2192 4.9% recovered, at zero cost in retrieval quality")

    s8 = Slide("s8", None)
    figure_slide(s8, "where it breaks", "Rotation is obfuscation, not encryption",
                 "figures/dark/alignment.png",
                 note="250 aligned pairs put the attacker back at the unprotected baseline")

    s9 = Slide("s9", None)
    text_slide(s9, "negative results, kept in", "Noise and quantization bought nothing",
               ["noise: < 1 point of leakage change at any usable level, then recall collapses",
                "int8: half the storage, identical leakage  \u00b7  only rotation was free"], size=38)

    s10 = Slide("s10", None)
    stat_slide(s10, "network audit", "0 external connections",
               "full ingest and query cycle  \u00b7  positive control caught 3 events, so the instrument works")
    return [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for slide in build():
        slide.fig.savefig(OUT / f"{slide.name}.png", facecolor=BG)
        plt.close(slide.fig)
    print("slides written to", OUT)


if __name__ == "__main__":
    main()
