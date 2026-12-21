#!/usr/bin/env python3
"""Render a real CLI session as a still image.

Nothing here is typed by hand: the commands are executed with subprocess and the
image is drawn from what they actually printed, so the screenshot cannot drift
away from the tool. The same script produces the light and the dark version.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DARK = os.environ.get("VAULTRAG_DARK") == "1"
OUT = ROOT / ("figures/dark/cli.png" if DARK else "figures/cli.png")

FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
FONT_B = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono-Bold.ttf"

BG = "#0b1016" if DARK else "#ffffff"
BAR = "#131b24" if DARK else "#eef2f4"
INK = "#e8eef5" if DARK else "#12161c"
MUTED = "#8b98a5" if DARK else "#5b6572"
ACCENT = "#2dd4bf" if DARK else "#0f766e"

W, PAD, LINE_H, CHARS = 1180, 26, 22, 96
TITLE_H = 34

# Only commands whose output is a fact about the corpus or the repository, never a
# timing. A latency printed in a screenshot would disagree with the measured table
# the moment the machine is busy, and a screenshot cannot carry that caveat.
COMMANDS = [
    ("vaultrag --help", [sys.executable, "-m", "vaultrag.cli", "--help"]),
    ("python -c \"read the measured baseline\"",
     [sys.executable, "-c",
      "import json;m=json.load(open('results/baseline.json'))['metrics'];"
      "print({k: m[k] for k in ('recall@10','mrr@10','ndcg@10','latency_ms_mean','n_vectors')})"]),
    ("python scripts/check_claims.py", [sys.executable, "scripts/check_claims.py"]),
]


def run(args: list[str]) -> str:
    r = subprocess.run(args, cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    text = (r.stdout or "").strip()
    if r.returncode != 0:
        text = (text + "\n" + (r.stderr or "").strip()).strip()
    return text


def main() -> None:
    lines: list[tuple[str, str]] = []
    for cmd, args in COMMANDS:
        lines.append(("prompt", f"$ {cmd}"))
        out = run(args)
        body: list[str] = []
        for raw in out.splitlines():
            while len(raw) > CHARS:
                body.append(raw[:CHARS])
                raw = raw[CHARS:]
            body.append(raw)
        # keep the first lines of each command's output, which is where the point is
        limit = 9 if cmd.startswith("vaultrag --help") else 12
        if len(body) > limit:
            body = body[:limit] + ["  ..."]
        lines.extend(("out", b) for b in body)
        lines.append(("out", ""))

    h = TITLE_H + PAD * 2 + LINE_H * len(lines)
    img = Image.new("RGB", (W, h), BG)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(str(FONT), 15)
    fb = ImageFont.truetype(str(FONT_B), 15)
    ft = ImageFont.truetype(str(FONT_B), 14)

    d.rectangle([0, 0, W, TITLE_H], fill=BAR)
    for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
    d.text((W / 2, TITLE_H / 2), "vaultrag — bash", font=ft, fill=MUTED, anchor="mm")

    y = TITLE_H + PAD
    for kind, text in lines:
        if kind == "prompt":
            d.text((PAD, y), text, font=fb, fill=ACCENT)
        else:
            colour = MUTED if text.startswith(('"', "}", "]", " ")) else INK
            d.text((PAD, y), text, font=f, fill=colour)
        y += LINE_H

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)} ({img.size[0]}x{img.size[1]}, {OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
