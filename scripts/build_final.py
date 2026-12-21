#!/usr/bin/env python3
"""Join Part 1 and Part 2 into the submitted video, without stream-copying audio.

Concatenating two AAC streams with -c copy produced a corrupt audio track (decoder
errors at the join), so this builds the video track by copying the already-correct
segments and rebuilds the audio track from the narration clips with the same
padding used for each segment. Video and audio therefore line up by construction.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video/out"
AUD = ROOT / "video/audio"
PART1 = [f"s{i}" for i in range(1, 11)]
PART2 = [f"T{i}" for i in range(1, 6)]
PAD = {"s": 0.35, "T": 0.45}


def probe(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def main() -> None:
    names = PART1 + PART2
    clips = [OUT / f"{n}.mp4" for n in names]
    missing = [str(c) for c in clips if not c.exists()]
    if missing:
        raise SystemExit(f"missing segment clips: {missing}")

    listing = OUT / "concat_all.txt"
    listing.write_text("\n".join(f"file '{c.name}'" for c in clips))
    silent = OUT / "all_video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-an", "-c:v", "copy", str(silent)], check=True)

    audio_files = []
    for n in names:
        p = AUD / f"{n}.wav"
        if not p.exists():
            raise SystemExit(f"missing narration {p}")
        audio_files.append(p)

    inputs = []
    for p in audio_files:
        inputs += ["-i", str(p)]
    pad_chain = []
    for i, n in enumerate(names):
        pad_chain.append(f"[{i}:a]aresample=48000,apad=pad_dur={PAD[n[0]]}[a{i}]")
    labels = "".join(f"[a{i}]" for i in range(len(names)))
    graph = ";".join(pad_chain) + f";{labels}concat=n={len(names)}:v=0:a=1[aout]"
    audio_track = OUT / "all_audio.m4a"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs,
                    "-filter_complex", graph, "-map", "[aout]",
                    "-c:a", "aac", "-b:a", "192k", str(audio_track)], check=True)

    final = ROOT / "video/vaultrag_final.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(audio_track),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy",
                    "-movflags", "+faststart", "-shortest", str(final)], check=True)

    v, a = probe(silent), probe(audio_track)
    total = probe(final)
    print(json.dumps({"final": str(final), "video_seconds": round(v, 1), "audio_seconds": round(a, 1),
                      "seconds": round(total, 1), "mmss": f"{int(total // 60)}:{int(total % 60):02d}",
                      "under_10_minutes": total <= 600}, indent=2))


if __name__ == "__main__":
    main()
