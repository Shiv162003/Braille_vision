#!/usr/bin/env python3
"""Writes a contact sheet of synthetic samples, with cell boxes and raised dots drawn.

    python ml/scripts/preview_synth.py OUT.png [--n 16] [--seed 0] [--size 320] [--raw] [--clean]

Boxes are green; raised dots (approximate, placed from the box) are red, unraised
positions are small blue ticks. --raw writes the images without any drawing.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from braille_dots import synth  # noqa: E402


def draw(sample: synth.SynthSample, dots: np.ndarray | None = None) -> np.ndarray:
    img = cv2.cvtColor(sample.image, cv2.COLOR_GRAY2BGR)
    for i, (cx, cy, w, h, bits) in enumerate(sample.cells):
        x0, y0 = cx - w / 2, cy - h / 2
        cv2.rectangle(img, (int(round(x0)), int(round(y0))), (int(round(x0 + w)), int(round(y0 + h))),
                      (0, 200, 0), 1)
        b = int(bits)
        for k in range(6):
            if dots is not None:
                px, py = dots[i, k]
            else:
                col, row = k // 3, k % 3
                px = cx + (col - 0.5) * w / synth.BOX_W_RATIO
                py = cy + (row - 1) * h / synth.BOX_H_RATIO
            p = (int(round(px - 0.5)), int(round(py - 0.5)))
            if (b >> k) & 1:
                cv2.circle(img, p, 1, (0, 0, 255), -1)
            else:
                cv2.drawMarker(img, p, (255, 120, 0), cv2.MARKER_TILTED_CROSS, 3, 1)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--raw", action="store_true", help="no boxes or dots drawn")
    ap.add_argument("--clean", action="store_true", help="use SynthConfig.clean()")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = synth.SynthConfig.clean() if args.clean else None
    tiles = []
    t0 = time.perf_counter()
    for _ in range(args.n):
        s, dbg = synth.render_sample_debug(rng, args.size, cfg)
        if args.raw:
            tiles.append(cv2.cvtColor(s.image, cv2.COLOR_GRAY2BGR))
        else:
            tiles.append(draw(s, dbg["dots"]))
    dt = (time.perf_counter() - t0) / args.n
    cols = int(math.ceil(math.sqrt(args.n)))
    rows = int(math.ceil(args.n / cols))
    gap = 4
    sheet = np.full((rows * (args.size + gap), cols * (args.size + gap), 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * (args.size + gap):r * (args.size + gap) + args.size,
              c * (args.size + gap):c * (args.size + gap) + args.size] = t
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, sheet)
    print(f"wrote {args.out}: {args.n} samples, {dt * 1000:.1f} ms per sample (incl. drawing)")


if __name__ == "__main__":
    main()
