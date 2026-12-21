#!/usr/bin/env python3
"""Assemble Part 2 from the terminal scenes and their narration, then join Part 1.

Each scene is rendered to the exact length of its narration clip, so the video
never runs ahead of the voice or cuts a line off.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO, OUT = ROOT / "video/audio", ROOT / "video/out"
SCENES = ["T1", "T2", "T3", "T4", "T5"]
PAD = 0.45


def probe(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def find(name: str) -> Path | None:
    for ext in (".wav", ".mp3", ".m4a", ".flac"):
        p = AUDIO / f"{name}{ext}"
        if p.exists():
            return p
    return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clips = []
    for scene in SCENES:
        aud = find(scene)
        if aud is None:
            sys.exit(f"missing narration audio for {scene} in video/audio/")
        dur = probe(aud) + PAD
        silent = OUT / f"{scene}_silent.mp4"
        subprocess.run([sys.executable, "scripts/render_terminal.py", "--scene", scene,
                        "--duration", f"{dur:.2f}", "--out", str(silent)], cwd=ROOT, check=True)
        muxed = OUT / f"{scene}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(aud),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-af", f"apad=pad_dur={PAD}",
                        "-shortest", str(muxed)], check=True)
        clips.append(muxed)

    part2 = ROOT / "video/vaultrag_part2.mp4"
    listing = OUT / "concat_part2.txt"
    listing.write_text("\n".join(f"file '{p.name}'" for p in clips))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", str(part2)], check=True)

    part1 = ROOT / "video/vaultrag_part1.mp4"
    final = ROOT / "video/vaultrag_final.mp4"
    listing2 = OUT / "concat_final.txt"
    listing2.write_text(f"file '{part1}'\nfile '{part2}'")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing2), "-c", "copy", "-movflags", "+faststart", str(final)], check=True)

    total = probe(final)
    print(json.dumps({"part2": str(part2), "final": str(final), "seconds": round(total, 1),
                      "mmss": f"{int(total // 60)}:{int(total % 60):02d}",
                      "under_10_minutes": total <= 600}, indent=2))


if __name__ == "__main__":
    main()
