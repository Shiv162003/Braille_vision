"""Decoding of the model output and the tiling helpers, mirroring the Kotlin core.

Everything here follows "The ML model contract" in ``android/ARCHITECTURE.md`` and
the ``vision`` package classes (``TilePlanner``, ``FramePreprocessor``,
``ModelOutputDecoder``, ``CellMerger``) so Python evaluation measures exactly what
the app will do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np

INPUT_SIZE = 320
OUTPUT_STRIDE = 4
OUTPUT_SIZE = 80
CHANNELS = 9
SIZE_SCALE = 64.0
CENTER_THRESHOLD = 0.35
DOT_THRESHOLD = 0.5


class Cell(NamedTuple):
    """One detected cell. Coordinates are input pixels (decode) or frame pixels (detect_image)."""
    cx: float
    cy: float
    w: float
    h: float
    bits: int
    confidence: float
    dot_probs: tuple


def find_peaks(heat: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Peaks of a 2-D heatmap, in row-major order.

    A peak has v >= threshold, v > every 3 x 3 neighbour that comes earlier in row-major
    order and v >= every neighbour that comes later (so on a plateau the first pixel wins).
    """
    heat = np.asarray(heat, np.float32)
    hgt, wid = heat.shape
    pad = np.full((hgt + 2, wid + 2), -np.inf, np.float32)
    pad[1:-1, 1:-1] = heat
    ok = heat >= threshold
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = pad[1 + dy:1 + dy + hgt, 1 + dx:1 + dx + wid]
            earlier = dy < 0 or (dy == 0 and dx < 0)
            ok &= (heat > nb) if earlier else (heat >= nb)
    ii, jj = np.nonzero(ok)
    return list(zip(ii.tolist(), jj.tolist()))


def subpixel_offset(heat: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Weighted mean offset (dx, dy) of the in-bounds 3 x 3 window around (i, j)."""
    hgt, wid = heat.shape
    sw = sx = sy = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = i + dy, j + dx
            if 0 <= y < hgt and 0 <= x < wid:
                v = float(heat[y, x])
                sw += v
                sx += v * dx
                sy += v * dy
    if sw <= 0:
        return 0.0, 0.0
    return sx / sw, sy / sw


def decode(output: np.ndarray, center_threshold: float = CENTER_THRESHOLD,
           dot_threshold: float = DOT_THRESHOLD, stride: int = OUTPUT_STRIDE) -> list[Cell]:
    """Decodes one model output (80, 80, 9) (or (1, 80, 80, 9)) into cells in INPUT pixels.

    Cells come in row-major order of their peak pixel.
    """
    out = np.asarray(output, np.float32)
    if out.ndim == 4:
        out = out[0]
    heat = out[..., 0]
    cells = []
    for i, j in find_peaks(heat, center_threshold):
        offx, offy = subpixel_offset(heat, i, j)
        x = (j + 0.5 + offx) * stride
        y = (i + 0.5 + offy) * stride
        probs = tuple(float(p) for p in out[i, j, 1:7])
        bits = 0
        for k, p in enumerate(probs):
            if p >= dot_threshold:
                bits |= 1 << k
        cells.append(Cell(float(x), float(y), float(out[i, j, 7]) * SIZE_SCALE,
                          float(out[i, j, 8]) * SIZE_SCALE, bits, float(heat[i, j]), probs))
    return cells


# --------------------------------------------------------------------------- tiles


@dataclass(frozen=True)
class Tile:
    """One square region of the frame fed to the model (mirrors Kotlin ``Tile``)."""
    x: float
    y: float
    source_size: float
    input_size: int = INPUT_SIZE

    @property
    def scale(self) -> float:
        """Model pixels per frame pixel."""
        return self.input_size / self.source_size

    def to_frame(self, input_x: float, input_y: float) -> tuple[float, float]:
        return self.x + input_x / self.scale, self.y + input_y / self.scale


_EPS = 1e-3   # same tolerance as Kotlin TilePlanner


def _axis_positions(length: float, source: float, overlap_fraction: float) -> list[float]:
    """Tile starts along one axis (full-frame case of Kotlin ``TilePlanner.axisPositions``)."""
    if length <= source + _EPS:
        return [0.0]
    stride = source * (1.0 - overlap_fraction)
    n = int(math.ceil((length - source) / stride - _EPS)) + 1
    return [i * stride for i in range(n - 1)] + [float(length - source)]


def plan_tiles(frame_w: int, frame_h: int, scale: float, input_size: int = INPUT_SIZE,
               overlap_fraction: float = 0.15) -> list[Tile]:
    """Tiles covering the frame at ``scale`` model pixels per frame pixel.

    sourceSize = input_size / scale; tiles overlap by overlap_fraction of sourceSize; the
    last tile in each row/column is shifted back to end exactly at the frame edge. Along an
    axis shorter than one tile, the single tile starts at 0. Order: rows top to bottom,
    left to right within a row.
    """
    source = input_size / scale
    xs = _axis_positions(frame_w, source, overlap_fraction)
    ys = _axis_positions(frame_h, source, overlap_fraction)
    return [Tile(x, y, source, input_size) for y in ys for x in xs]


def preprocess_tile(gray: np.ndarray, tile: Tile) -> np.ndarray:
    """The tile's pixels / 255 as (input, input) float32, bilinear, edge-clamped.

    Input pixel (i, j) samples the frame at fx = tile.x + (j + 0.5) / scale - 0.5,
    fy = tile.y + (i + 0.5) / scale - 0.5.
    """
    g = np.asarray(gray, np.float32)
    hgt, wid = g.shape
    n = tile.input_size
    idx = (np.arange(n, dtype=np.float64) + 0.5) / tile.scale - 0.5
    fx = tile.x + idx
    fy = tile.y + idx
    x0 = np.floor(fx)
    y0 = np.floor(fy)
    wx = (fx - x0).astype(np.float32)
    wy = (fy - y0).astype(np.float32)
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    x1 = np.clip(x0 + 1, 0, wid - 1)
    y1 = np.clip(y0 + 1, 0, hgt - 1)
    x0 = np.clip(x0, 0, wid - 1)
    y0 = np.clip(y0, 0, hgt - 1)
    top = g[y0][:, x0] * (1 - wx) + g[y0][:, x1] * wx
    bot = g[y1][:, x0] * (1 - wx) + g[y1][:, x1] * wx
    out = top * (1 - wy)[:, None] + bot * wy[:, None]
    return (out / 255.0).astype(np.float32)


def map_to_frame(cells: list[Cell], tile: Tile) -> list[Cell]:
    """Maps cells from model input pixels to frame pixels through ``tile``."""
    s = tile.scale
    return [c._replace(cx=tile.x + c.cx / s, cy=tile.y + c.cy / s, w=c.w / s, h=c.h / s)
            for c in cells]


def merge_cells(cells: list[Cell], distance_factor: float = 0.5) -> list[Cell]:
    """Non-maximum suppression across tiles (mirrors Kotlin ``CellMerger``).

    Two cells are duplicates when their centres are closer than
    distance_factor * min(widths); the higher-confidence one is kept (stable on ties).
    Output sorted by confidence, descending.
    """
    order = sorted(cells, key=lambda c: -c.confidence)
    kept: list[Cell] = []
    for c in order:
        dup = False
        for k in kept:
            lim = distance_factor * min(c.w, k.w)
            if (c.cx - k.cx) ** 2 + (c.cy - k.cy) ** 2 < lim * lim:
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


PredictFn = Callable[[np.ndarray], np.ndarray]


def detect_image(gray: np.ndarray, predict_fn: PredictFn, scale: float = 1.0,
                 center_threshold: float = CENTER_THRESHOLD, dot_threshold: float = DOT_THRESHOLD,
                 input_size: int = INPUT_SIZE, overlap_fraction: float = 0.15,
                 batch_size: int = 8) -> list[Cell]:
    """Runs the full detector on a grayscale uint8 image; cells in frame pixels.

    ``predict_fn`` maps a batch (n, input, input, 1) float32 to (n, 80, 80, 9).
    """
    hgt, wid = gray.shape[:2]
    tiles = plan_tiles(wid, hgt, scale, input_size, overlap_fraction)
    found: list[Cell] = []
    for b in range(0, len(tiles), batch_size):
        chunk = tiles[b:b + batch_size]
        batch = np.stack([preprocess_tile(gray, t) for t in chunk])[..., None]
        outs = np.asarray(predict_fn(batch))
        for t, o in zip(chunk, outs):
            found.extend(map_to_frame(decode(o, center_threshold, dot_threshold), t))
    return merge_cells(found)


def detect_auto_scale(gray: np.ndarray, predict_fn: PredictFn, target_cell_height: float = 34.0,
                      min_scale: float = 0.3, max_scale: float = 2.0, min_cells: int = 5,
                      **kw) -> tuple[list[Cell], float]:
    """Runs at scale 1.0, then once more at target / median detected height (if >= min_cells)."""
    cells = detect_image(gray, predict_fn, 1.0, **kw)
    if len(cells) < min_cells:
        return cells, 1.0
    med = float(np.median([c.h for c in cells]))
    if med <= 0:
        return cells, 1.0
    scale = float(np.clip(target_cell_height / med, min_scale, max_scale))
    if abs(scale - 1.0) < 1e-3:
        return cells, 1.0
    return detect_image(gray, predict_fn, scale, **kw), scale
