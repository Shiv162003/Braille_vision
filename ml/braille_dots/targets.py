"""Training targets for the Braille dot model.

The model contract (see ``android/ARCHITECTURE.md``) has an 80 x 80 output grid with
stride 4 over a 320 x 320 input. Output pixel (i, j) covers input pixels
y in [4i, 4i + 4), x in [4j, 4j + 4); its centre is at ((j + 0.5) * 4, (i + 0.5) * 4).

For every cell (cx, cy, w, h, bits) in input pixels:

* ``heat`` gets a Gaussian centred at the continuous output position
  (cx / 4 - 0.5, cy / 4 - 0.5), and exactly 1.0 at the output pixel that holds
  the centre (i = floor(cy / 4), j = floor(cx / 4)). The decoder's 3 x 3
  weighted mean then recovers the sub-pixel offset from the neighbours.
* ``dots``, ``size`` and ``mask`` are written in the 3 x 3 output pixels around
  that peak pixel. Where two cells' windows overlap, the nearer centre wins.
"""

from __future__ import annotations

import numpy as np

SIZE_SCALE = 64.0
NUM_DOTS = 6

# Packed target layout used by the training pipeline: heat, dots x6, size x2, mask.
PACKED_CHANNELS = 10


def gaussian_sigma(cell_w: float, cell_h: float, stride: int = 4,
                   divisor: float = 6.0, min_sigma: float = 0.6) -> float:
    """Gaussian sigma in output pixels for a cell of the given size (input pixels)."""
    return max(min_sigma, float(cell_w) / stride / divisor)


def make_targets(cells: np.ndarray, input_size: int = 320, stride: int = 4,
                 sigma_divisor: float = 6.0, min_sigma: float = 0.6) -> dict[str, np.ndarray]:
    """Builds the dense targets for one image.

    Args:
        cells: float array (N, 5): cx, cy, w, h, bits in input pixels; bits 1..63,
            bit k-1 = dot k. N may be 0.
        input_size: model input side in pixels.
        stride: output stride.

    Returns:
        dict with float32 arrays ``heat`` (S, S, 1), ``dots`` (S, S, 6),
        ``size`` (S, S, 2) holding (w / 64, h / 64), and ``mask`` (S, S, 1),
        where S = input_size // stride.
    """
    s = input_size // stride
    heat = np.zeros((s, s), np.float32)
    dots = np.zeros((s, s, NUM_DOTS), np.float32)
    size = np.zeros((s, s, 2), np.float32)
    mask = np.zeros((s, s), np.float32)
    owner_dist = np.full((s, s), np.inf, np.float32)

    cells = np.asarray(cells, np.float32).reshape(-1, 5)
    if len(cells):
        ys = np.arange(s, dtype=np.float32)[:, None]
        xs = np.arange(s, dtype=np.float32)[None, :]
    for cx, cy, w, h, bits in cells:
        if not (0 <= cx < input_size and 0 <= cy < input_size):
            continue
        ox = cx / stride - 0.5          # continuous output coordinates
        oy = cy / stride - 0.5
        j = min(max(int(np.floor(cx / stride)), 0), s - 1)
        i = min(max(int(np.floor(cy / stride)), 0), s - 1)
        sigma = gaussian_sigma(w, h, stride, sigma_divisor, min_sigma)
        r = int(np.ceil(3 * sigma)) + 1
        y0, y1 = max(0, i - r), min(s, i + r + 1)
        x0, x1 = max(0, j - r), min(s, j + r + 1)
        g = np.exp(-((xs[:, x0:x1] - ox) ** 2 + (ys[y0:y1] - oy) ** 2) / (2 * sigma * sigma))
        np.maximum(heat[y0:y1, x0:x1], g, out=heat[y0:y1, x0:x1])

        b = int(round(bits))
        dot_vec = np.array([(b >> k) & 1 for k in range(NUM_DOTS)], np.float32)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                if not (0 <= ii < s and 0 <= jj < s):
                    continue
                d = (jj - ox) ** 2 + (ii - oy) ** 2
                if d < owner_dist[ii, jj]:
                    owner_dist[ii, jj] = d
                    dots[ii, jj] = dot_vec
                    size[ii, jj] = (w / SIZE_SCALE, h / SIZE_SCALE)
                    mask[ii, jj] = 1.0

    # Peaks last, so a neighbour's Gaussian can never lower them below 1.
    for cx, cy, w, h, bits in cells:
        if 0 <= cx < input_size and 0 <= cy < input_size:
            j = min(max(int(np.floor(cx / stride)), 0), s - 1)
            i = min(max(int(np.floor(cy / stride)), 0), s - 1)
            heat[i, j] = 1.0

    return {
        "heat": heat[..., None],
        "dots": dots,
        "size": size,
        "mask": mask[..., None],
    }


def pack_targets(t: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenates targets into one (S, S, 10) array: heat, dots, size, mask."""
    return np.concatenate([t["heat"], t["dots"], t["size"], t["mask"]], axis=-1)
