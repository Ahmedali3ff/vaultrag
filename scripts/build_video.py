#!/usr/bin/env python3
"""Assemble the video from slides + narration clips with ffmpeg.

Expects video/audio/s1.wav ... s10.wav (any extension ffmpeg reads) and
video/slides/s1.png ... s10.png. Each segment gets a slow zoom so the frame is
never completely static, and 0.35 s of tail so cuts breathe.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDES, AUDIO, OUT = ROOT / "video/slides", ROOT / "video/audio", ROOT / "video/out"
SEGMENTS = [f"s{i}" for i in range(1, 11)]
FPS = 30


def probe(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def find_audio(name: str) -> Path | None:
    for ext in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
        p = AUDIO / f"{name}{ext}"
        if p.exists():
            return p
    return None


def segment(name: str, pad: float = 0.35) -> Path:
    img, aud = SLIDES / f"{name}.png", find_audio(name)
    dur = probe(aud) + pad
    dst = OUT / f"{name}.mp4"
    frames = int(dur * FPS)
    vf = (
        f"scale=2560:-1,zoompan=z='min(1.0+0.0008*on,1.05)':d={frames}:s=1920x1080:fps={FPS},"
        f"format=yuv420p"
    )
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-loop", "1", "-i", str(img), "-i", str(aud),
        "-vf", vf, "-t", f"{dur:.3f}",
        "-af", f"apad=pad_dur={pad},aresample=48000",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "21",
        "-c:a", "aac", "-b:a", "160k", "-shortest", str(dst),
    ], check=True)
    return dst


def main() -> None:
    missing = [s for s in SEGMENTS if not find_audio(s)]
    if missing:
        sys.exit(f"missing narration audio for: {', '.join(missing)}  (expected in video/audio/)")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found")
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [segment(s) for s in SEGMENTS]
    listing = OUT / "concat.txt"
    listing.write_text("\n".join(f"file '{p.name}'" for p in parts))
    final = ROOT / "video/vaultrag_part1.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", str(final)], check=True)
    total = sum(probe(p) for p in parts)
    print(json.dumps({"video": str(final), "seconds": round(total, 1),
                      "mmss": f"{int(total//60)}:{int(total%60):02d}"}, indent=2))


if __name__ == "__main__":
    main()
