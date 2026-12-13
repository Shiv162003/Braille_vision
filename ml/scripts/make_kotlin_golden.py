"""Copies golden decoder data written by export_tflite.py into the Kotlin core tests.

The Kotlin test (core/src/test/.../vision/GoldenDecoderTest.kt) decodes the same raw model
output and must find the same cells as the Python reference decoder.

Usage:
    python scripts/make_kotlin_golden.py GOLDEN.f32 GOLDEN.json OUT_DIR
"""
import json
import shutil
import sys
from pathlib import Path


def write_csv(path: Path, cells: list) -> None:
    with open(path, "w") as f:
        f.write("cx,cy,w,h,bits,confidence\n")
        for c in cells:
            f.write(f"{c['cx']:.6f},{c['cy']:.6f},{c['w']:.6f},{c['h']:.6f},{int(c['bits'])},{c['confidence']:.6f}\n")


def main() -> None:
    raw, js, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(js.read_text())
    shutil.copyfile(raw, out / "golden_output.f32")
    write_csv(out / "cells_identity_tile.csv", d["cells"])
    write_csv(out / "cells_example_tile.csv", d["cells_example_tile"])
    t = d["example_tile"]
    (out / "example_tile.txt").write_text(f"{t['x']},{t['y']},{t['sourceSize']},{t['inputSize']}\n")
    print(f"wrote {len(d['cells'])} + {len(d['cells_example_tile'])} cells to {out}")


if __name__ == "__main__":
    main()
