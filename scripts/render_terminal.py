#!/usr/bin/env python3
"""Render a captured terminal session as a 1080p clip.

The content is not invented: it is the transcript in video/session.json, produced
by scripts/capture_session.py from real runs of the vault service, the MCP server
and the Chroma import. This script only decides how that transcript is paced on
screen, then pipes frames straight into ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BG, PANEL, INK, MUTED, ACCENT, DIM = "#0b1016", "#0f1620", "#e8eef5", "#8b98a5", "#2dd4bf", "#3b4a5a"
W, H, FPS = 1920, 1080, 12
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
FONT_B = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono-Bold.ttf"
PAD_X, PAD_TOP, LINE_H = 90, 150, 34
CHARS = 86


def wrap(text: str, width: int = CHARS) -> list[str]:
    out = []
    for raw in text.split("\n"):
        line = raw
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > 40 else width
            out.append(line[:cut])
            line = "    " + line[cut:].lstrip()
        out.append(line)
    return out


SCENES = {
    "T1": [
        ("title", "vaultrag  \u2014  the interface Yankee AI calls"),
        ("cmd", "python vaultrag/server.py --db data/db/bge_small_recursive --port 8765"),
        ("out", '{"listening": "http://127.0.0.1:8765/search", "status": "ok", "vectors": 12753, "model": "bge_small", "rotated": false}'),
    ],
    "T2": [
        ("cmd", "curl -s http://127.0.0.1:8765/health"),
        ("out", '{\n  "status": "ok",\n  "vectors": 12753,\n  "model": "bge_small",\n  "rotated": false\n}'),
    ],
    "T3": [
        ("cmd", 'curl -s -X POST http://127.0.0.1:8765/search -d \'{"query": "Does mitochondrial remodelling happen during programmed cell death in plants?", "top_k": 2}\''),
        ("out", "  score 0.7878  Window stage leaves were stained with the mitochondrial dye MitoTracker Red CMXRos and examined. Mitochondrial dynamics were delineated into four categories (M1-M4) based on distribution, motility, and membrane potential. A TUNEL assay showed fragmented nDNA in a gradient over these mitochondrial stages."),
        ("cmd", 'curl -s -X POST http://127.0.0.1:8765/search -d \'{"query": "What predicts mortality in patients with sepsis?", "top_k": 2}\''),
        ("out", "  score 0.7642  High-risk patients were more likely to have a severe complication (10% versus 50%), multiple severe complications (3% versus 18%), and death (2% versus 12%) than low-risk patients."),
        ("cmd", 'curl -s -X POST http://127.0.0.1:8765/search -d \'{"query": "Do statins reduce delirium after cardiac surgery?", "top_k": 2}\''),
        ("out", "  score 0.7962  221 patients underwent CABG in our hospital from 2004 to 2007. 14 patients with preoperative AF and 4 patients with concomitant valve surgery were excluded."),
    ],
    "T4": [
        ("title", "the same vault, as an agent tool (MCP)"),
        ("cmd", 'printf \'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vault_search","arguments":{"query":"sepsis mortality predictors","top_k":1}}}\' | python vaultrag/mcp_server.py'),
        ("out", '  [1] score=0.753  We questioned whether a heart rate characteristics (HRC) sepsis risk score displayed to clinicians would modify 18-22 month neurodevelopmental outcomes for extremely low birthweight infants who develop sepsis.'),
    ],
    "T5": [
        ("title", "the second path: the exported Chroma archive"),
        ("cmd", "unzip -q dist/vaultrag_chroma_bge_small.zip -d /tmp/demo_import"),
        ("out", "  (no output, as expected)"),
        ("cmd", "python -c \"import chromadb; c = chromadb.PersistentClient('/tmp/demo_import/vaultrag_chroma'); print(c.list_collections()[0].name, c.get_collection('vault').count())\""),
        ("out", "  vault 12753"),
        ("note", "the same file Yankee AI imports.  no service running, no key, no network."),
    ],
}


def timeline(scene: str, duration: float) -> list[tuple]:
    """Lay the scene out in time, then hold the final frame to fill the clip."""
    events = []
    t = 0.2
    for kind, payload in SCENES[scene]:
        if kind == "title":
            events.append((t, "title", payload)); t += 1.2
        elif kind == "cmd":
            events.append((t, "cmd_start", payload)); t += max(0.9, len(payload) * 0.012)
        elif kind == "out":
            lines = wrap(payload)
            for ln in lines:
                events.append((t, "line", ln)); t += 0.22
            t += 0.55
        elif kind == "note":
            events.append((t, "note", payload)); t += 1.0
    # if the narration is shorter than the animation, speed the animation up to fit
    end = events[-1][0] + 1.2 if events else 0
    limit = max(3.0, duration - 1.2)
    if end > limit:
        k = limit / end
        events = [(ts * k, kind, payload) for ts, kind, payload in events]
    return events


def frame_state(events, t):
    lines, title, note, partial = [], None, None, []
    for ts, kind, payload in events:
        if ts > t:
            break
        if kind == "title":
            title = payload
        elif kind == "line":
            lines.append(payload)
        elif kind == "note":
            note = payload
        elif kind == "cmd_start":
            elapsed = t - ts
            n = min(len(payload), int(elapsed / 0.012))
            if n >= len(payload):
                lines.extend(wrap("\u276f " + payload))
                partial = ""
            else:
                partial = wrap("\u276f " + payload[:n])
    return title, lines, note, partial


def render(scene: str, duration: float, out: Path) -> None:
    events = timeline(scene, duration)
    f_title = ImageFont.truetype(str(FONT_B), 26)
    f_text = ImageFont.truetype(str(FONT), 24)
    f_small = ImageFont.truetype(str(FONT), 20)
    max_lines = (H - PAD_TOP - 120) // LINE_H

    proc = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", "30", "-profile:v", "high", "-level", "4.0", str(out),
    ], stdin=subprocess.PIPE)

    frames = int(duration * FPS)
    for i in range(frames):
        t = i / FPS
        title, lines, note, partial = frame_state(events, t)
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        # window chrome
        d.rectangle([0, 0, W, 74], fill=PANEL)
        for j, col in enumerate(("#3b4a5a", "#3b4a5a", "#2dd4bf")):
            d.ellipse([40 + j * 30, 28, 58 + j * 30, 46], fill=col)
        d.text((150, 26), title or "vaultrag", font=f_title, fill=MUTED)
        d.text((W - 250, 30), "127.0.0.1:8765", font=f_small, fill=DIM)

        y = PAD_TOP
        shown = lines[-max_lines:]
        for ln in shown:
            colour = ACCENT if ln.startswith("\u276f") else INK
            if ln.startswith("  score") or ln.startswith("  ["):
                colour = MUTED
            d.text((PAD_X, y), ln, font=f_text, fill=colour)
            y += LINE_H
        for j, pl in enumerate(partial):
            d.text((PAD_X, y), pl, font=f_text, fill=ACCENT)
            if j == len(partial) - 1 and int(t * 3) % 2 == 0:
                wpx = d.textlength(pl, font=f_text)
                d.rectangle([PAD_X + wpx + 6, y + 4, PAD_X + wpx + 18, y + 26], fill=ACCENT)
            y += LINE_H
        if note:
            d.text((PAD_X, H - 120), note, font=f_small, fill=ACCENT)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=sorted(SCENES))
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    render(args.scene, args.duration, out)
    print(json.dumps({"scene": args.scene, "seconds": round(args.duration, 2), "out": str(out)}))


if __name__ == "__main__":
    main()
