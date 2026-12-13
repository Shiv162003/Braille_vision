"""Reads Braille cells in one photo with the dot model and prints them row by row.

Useful to try the model on your own photos before putting it on a phone.

    python scripts/read_photo.py --model ../android/app/src/main/assets/braille_dots.tflite \
        --image ../samples/learning_sheet_cropped.jpg --out /tmp/read.png [--scale 1.0]

Without --scale it uses the same automatic scale rule as the app (run at 1.0, then
re-run so cells are about 34 px tall). Letters use the a-z table only (uncontracted);
other patterns are printed as Unicode Braille.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from braille_dots.decode import detect_auto_scale, detect_image  # noqa: E402
from evaluate import make_predict_fn  # noqa: E402

LETTERS = {
    "a": (1,), "b": (1, 2), "c": (1, 4), "d": (1, 4, 5), "e": (1, 5), "f": (1, 2, 4), "g": (1, 2, 4, 5),
    "h": (1, 2, 5), "i": (2, 4), "j": (2, 4, 5), "k": (1, 3), "l": (1, 2, 3), "m": (1, 3, 4),
    "n": (1, 3, 4, 5), "o": (1, 3, 5), "p": (1, 2, 3, 4), "q": (1, 2, 3, 4, 5), "r": (1, 2, 3, 5),
    "s": (2, 3, 4), "t": (2, 3, 4, 5), "u": (1, 3, 6), "v": (1, 2, 3, 6), "w": (2, 4, 5, 6),
    "x": (1, 3, 4, 6), "y": (1, 3, 4, 5, 6), "z": (1, 3, 5, 6),
}
BITS_TO_LETTER = {sum(1 << (d - 1) for d in dots): ch for ch, dots in LETTERS.items()}


def to_text(bits: int) -> str:
    return BITS_TO_LETTER.get(int(bits), chr(0x2800 + int(bits)))


def rows_of(cells, gap_factor: float = 0.6):
    """Groups cells into rows by centre y (simple; the app uses LineAssembler)."""
    if not cells:
        return []
    med_h = float(np.median([c.h for c in cells]))
    rows, current = [], []
    for c in sorted(cells, key=lambda c: c.cy):
        if current and c.cy - current[-1].cy > gap_factor * med_h:
            rows.append(sorted(current, key=lambda c: c.cx))
            current = []
        current.append(c)
    rows.append(sorted(current, key=lambda c: c.cx))
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--out", default=None, help="where to save a picture with the cells drawn")
    a = ap.parse_args(argv)

    gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        sys.exit(f"cannot read {a.image}")
    predict = make_predict_fn(a.model)
    if a.scale is None:
        cells, scale = detect_auto_scale(gray, predict)
    else:
        scale = a.scale
        cells = detect_image(gray, predict, scale)
    print(f"image {gray.shape[1]}x{gray.shape[0]}, scale {scale:.2f}, {len(cells)} cells")
    for r, row in enumerate(rows_of(cells), 1):
        print(f"row {r}: " + " ".join(to_text(c.bits) for c in row))

    if a.out:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for c in cells:
            p1 = (int(c.cx - c.w / 2), int(c.cy - c.h / 2))
            p2 = (int(c.cx + c.w / 2), int(c.cy + c.h / 2))
            cv2.rectangle(vis, p1, p2, (255, 120, 0), 1)
            cv2.putText(vis, to_text(c.bits), (p1[0], p1[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(a.out, vis)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
