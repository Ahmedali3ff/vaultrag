#!/usr/bin/env python3
"""Fail the build if any slide text leaves the safe area or is hard to read.

Two real measurements, taken from the rendered canvas rather than by eye:

1. Safe area. Every text artist's window extent must sit inside a frame inset by
   SAFE_PX on all four sides. Catches headlines that run off the edge.
2. Contrast. For each text box, the background is taken as the dominant colour of
   the pixels behind it (the text itself is a minority of its own box), and the
   WCAG contrast ratio between that background and the declared text colour must
   clear the threshold registered with the artist. Catches pale text on pale boxes.

Exit code 1 if anything fails, so this can gate the video build.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_slides as ms  # noqa: E402

SAFE_PX = 56


def luminance(rgb) -> float:
    c = np.array(rgb, dtype=float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def contrast(fg, bg) -> float:
    a, b = luminance(fg), luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def dominant_background(region: np.ndarray, fg) -> tuple:
    """Median colour of the pixels behind the text, ignoring the text itself."""
    rgb = region[:, :, :3].reshape(-1, 3).astype(float)
    if rgb.max() > 1.5:          # canvas buffer is uint8, colours are 0..1
        rgb = rgb / 255.0
    if rgb.size == 0:
        return (0.0, 0.0, 0.0)
    dist = np.linalg.norm(rgb - np.array(fg), axis=1)
    keep = rgb[dist > 0.12]
    if keep.size == 0:
        keep = rgb
    return tuple(float(x) for x in np.median(keep, axis=0))


def self_test() -> bool:
    """Prove the checker catches the two failures it was written for."""
    from matplotlib.patches import Rectangle

    bad = ms.Slide("selftest", None)
    fig, ax = ms.canvas()
    bad.fig = fig
    ax.add_patch(Rectangle((1.0, 3.0), 6.0, 1.2, facecolor="#f4f5f7", edgecolor="none"))
    bad.texts.append((ax.text(1.2, 3.6, "pale label on a pale box", fontsize=16, color="#cfd6de"), 4.5))
    bad.texts.append((ax.text(1.0, 5.0, "0 external connections and a headline that keeps going past the edge",
                              fontsize=110, color="#e8eef5", fontweight="bold"), 3.0))
    caught, ratios = [], []
    fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    buf = np.asarray(fig.canvas.buffer_rgba()); H, W = buf.shape[:2]
    for artist, min_ratio in bad.texts:
        bb = artist.get_window_extent(renderer)
        inside = (bb.x0 >= SAFE_PX and bb.x1 <= W - SAFE_PX and (H - bb.y1) >= SAFE_PX and (H - bb.y0) <= H - SAFE_PX)
        fg = to_rgb(artist.get_color())
        reg = buf[max(0, int(H - bb.y1)):min(H, int(H - bb.y0)), max(0, int(bb.x0)):min(W, int(bb.x1))]
        ratio = contrast(fg, dominant_background(reg, fg))
        ratios.append(ratio)
        caught.append(not inside or ratio < min_ratio)
    ms.plt.close(fig)
    print(f"self-test: overflow caught={caught[1]}, low-contrast caught={caught[0]} (ratios {ratios[0]:.2f}, {ratios[1]:.2f})")
    return all(caught)


def main() -> None:
    failures = []
    print(f"{'slide':6} {'text':46} {'box':22} {'ratio':>6}  verdict")
    print("-" * 96)
    for slide in ms.build():
        fig = slide.fig
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        buf = np.asarray(fig.canvas.buffer_rgba())
        H, W = buf.shape[:2]

        for artist, min_ratio in slide.texts:
            bb = artist.get_window_extent(renderer)
            x0, x1 = bb.x0, bb.x1
            y0, y1 = H - bb.y1, H - bb.y0
            inside = (x0 >= SAFE_PX and x1 <= W - SAFE_PX and y0 >= SAFE_PX and y1 <= H - SAFE_PX)
            fg = to_rgb(artist.get_color())
            reg = buf[max(0, int(y0)):min(H, int(y1)), max(0, int(x0)):min(W, int(x1))]
            bg = dominant_background(reg, fg)
            ratio = contrast(fg, bg)
            ok = inside and ratio >= min_ratio
            label = artist.get_text().replace("\n", " ")[:44]
            box = f"{int(x0)},{int(y0)}-{int(x1)},{int(y1)}"
            print(f"{slide.name:6} {label:46} {box:22} {ratio:6.2f}  {'ok' if ok else 'FAIL'}")
            if not ok:
                why = []
                if not inside:
                    why.append("outside safe area")
                if ratio < min_ratio:
                    why.append(f"contrast {ratio:.2f} < {min_ratio}")
                failures.append((slide.name, label, "; ".join(why)))

        for img in slide.images:
            # an embedded figure must sit on the slide background, not a white box
            corner = img[2, 2, :3]
            if np.abs(np.array(corner) - np.array(to_rgb(ms.BG))).max() > 0.06:
                failures.append((slide.name, "<embedded image>", "figure background is not the slide background"))
        ms.plt.close(fig)

    print()
    if failures:
        print(f"FAILED: {len(failures)} problem(s)")
        for f in failures:
            print("  -", " | ".join(f))
        sys.exit(1)
    print("PASSED: every text box is inside the safe area and clears its contrast threshold")
    if not self_test():
        print("WARNING: the checker did not catch a deliberately broken slide; do not trust a pass")
        sys.exit(1)


if __name__ == "__main__":
    main()
