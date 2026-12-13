"""Procedural synthetic training data: photos of embossed Braille pages.

Everything here is generated from scratch with numpy / OpenCV (no pixels, textures or
crops from any dataset). A sample is a grayscale square image plus one label row per
FRONT-side Braille cell whose centre lies inside the image:

    cx, cy, w, h, bits

* Pixel coordinates are continuous: pixel (row i, col j) covers x in [j, j + 1),
  y in [i, i + 1), so its centre is (j + 0.5, i + 0.5).
* (cx, cy) is the centre of the cell's 2 x 3 dot grid (whether or not each dot is raised).
* The cell box is the dot grid plus BOX_MARGIN dot spacings on every side, so before any
  transform w = 1.9 d and h = 2.9 d (d = dot spacing). This matches the hand-labelled
  AngelinaDataset boxes (measured box_h / d = 2.86 books, 3.07 handwritten; box_w / d =
  1.98 and 1.95). After the geometric augmentation, (w, h) is the axis-aligned extent of
  the four transformed box corners.
* bits is 1..63, bit k-1 = dot k (dots 1-2-3 down the left column, 4-5-6 down the right).
  Blank cells (spaces) and back-side cells (dimples on two-sided pages) are never labelled.

How a page is made (all at the final resolution, so it is fast):

1. Layout in "page" coordinates: Braille lines on a fixed cell grid, English-like text
   (letter frequencies, capital and number signs, punctuation) or random patterns,
   word gaps, ragged line ends, indents, margins, optional page edge, optional back side.
2. A height field: dots are splatted (bilinear) as impulses and convolved with one
   anti-aliased dome kernel per page; back-side dots get negative height (dimples).
   Paper grain, fibres, cockling and creases are added to the same height field.
3. Shading from the height field: Lambert term for a directional light (random azimuth
   and elevation), cast shadows by ray marching the height field toward the light,
   ambient occlusion at dot bases, optional specular sheen, soft hand shadows that only
   remove the direct light.
4. Albedo: paper tone, mottling, printed text, pencil scribbles, background table.
5. One cv2.remap applies rotation, keystone perspective and a smooth page-curl field.
   Labels are mapped with the same transform (fixed-point inverse of the remap).
6. Camera: fingers in the frame, vignetting, light fall-off, defocus or motion blur,
   exposure, shot and read noise, tone curve, ISP sharpening, colour tint + chroma JPEG,
   JPEG quality 40..95.

About 8 % of samples are negatives with no front-side Braille at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# ----------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------

BOX_MARGIN = 0.45                    # box margin around the dot grid, in dot spacings
BOX_W_RATIO = 1.0 + 2 * BOX_MARGIN   # box width / dot spacing  (1.9)
BOX_H_RATIO = 2.0 + 2 * BOX_MARGIN   # box height / dot spacing (2.9)

# Letter bits (bit k-1 = dot k), a..z.
LETTER_BITS = np.array([
    1, 3, 9, 25, 17, 11, 27, 19, 10, 26,          # a b c d e f g h i j
    5, 7, 13, 29, 21, 15, 31, 23, 14, 30,         # k l m n o p q r s t
    37, 39, 58, 45, 61, 53,                       # u v w x y z
], dtype=np.int32)
LETTER_FREQ = np.array([
    8.17, 1.49, 2.78, 4.25, 12.70, 2.23, 2.02, 6.09, 6.97, 0.15, 0.77, 4.03, 2.41,
    6.75, 7.51, 1.93, 0.10, 5.99, 6.33, 9.06, 2.76, 0.98, 2.36, 0.15, 1.97, 0.07,
], dtype=np.float64)
LETTER_FREQ /= LETTER_FREQ.sum()
LETTER_CDF = np.cumsum(LETTER_FREQ)
# UEB punctuation: , . ? ! ' - ; :
PUNCT_BITS = np.array([2, 50, 38, 22, 4, 36, 6, 18], dtype=np.int32)
PUNCT_FREQ = np.array([0.35, 0.3, 0.06, 0.04, 0.08, 0.08, 0.05, 0.04])
PUNCT_CDF = np.cumsum(PUNCT_FREQ / PUNCT_FREQ.sum())
CAPITAL_SIGN = 32   # dot 6
NUMBER_SIGN = 60    # dots 3 4 5 6

# Dot offsets in units of (dx, dy) for dots 1..6.
DOT_COL = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
DOT_ROW = np.array([0, 1, 2, 0, 1, 2], dtype=np.float32)

_HERSHEY = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX_SMALL,
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX]
_ALPHABET = "abcdefghijklmnopqrstuvwxyz      ABCDEFGHIJKLMNOPQRSTUVWXYZ.,0123456789"


# ----------------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------------

@dataclass
class SynthSample:
    image: np.ndarray   # uint8, shape (size, size), grayscale
    cells: np.ndarray   # float32, shape (N, 5): cx, cy, w, h, bits (pixels in this image)


@dataclass(frozen=True)
class SynthConfig:
    """Switches for the augmentation families. The default is the full training mix."""
    geometry: bool = True        # rotation, keystone, page curl
    photometric: bool = True     # blur, noise, exposure, tone curve, vignette, JPEG
    clutter: bool = True         # back side, ink, page edge, hand shadows, fingers, creases
    random_light: bool = True    # random light direction and relief strength
    negative_prob: float = 0.08
    box_h_range: tuple = (20.0, 64.0)   # cell box height before transforms, log-uniform

    @staticmethod
    def clean() -> "SynthConfig":
        """Upright, single-sided, noise-free pages lit from the top left (for tests)."""
        return SynthConfig(geometry=False, photometric=False, clutter=False,
                           random_light=False, negative_prob=0.0, box_h_range=(30.0, 40.0))


DEFAULT_CONFIG = SynthConfig()


def render_sample(rng: np.random.Generator, size: int = 320,
                  config: SynthConfig | None = None) -> SynthSample:
    """Renders one synthetic photo of a Braille page (or a negative) with its labels."""
    sample, _ = render_sample_debug(rng, size, config)
    return sample


def render_sample_debug(rng: np.random.Generator, size: int = 320,
                        config: SynthConfig | None = None) -> tuple[SynthSample, dict]:
    """Like render_sample, plus a dict with ``dots`` (N, 6, 2): every labelled cell's six
    dot positions in image pixels (same convention as cells), and ``negative`` (bool)."""
    return _Renderer(rng, size, config or DEFAULT_CONFIG).run()


def generate_shard(path: str, n: int, seed: int, size: int = 320) -> None:
    """Writes an .npz with images (n,size,size) uint8 and cells as a ragged list (object array or
       concatenated with an offsets array: keys 'images', 'cells', 'offsets' where cells of sample i are
       cells[offsets[i]:offsets[i+1]])."""
    rng = np.random.default_rng(seed)
    images = np.empty((n, size, size), np.uint8)
    cells, offsets = [], [0]
    for i in range(n):
        s = render_sample(rng, size)
        images[i] = s.image
        cells.append(s.cells)
        offsets.append(offsets[-1] + len(s.cells))
    allc = np.concatenate(cells, 0).astype(np.float32) if n else np.zeros((0, 5), np.float32)
    np.savez_compressed(path, images=images, cells=allc.reshape(-1, 5),
                        offsets=np.asarray(offsets, np.int64))


def load_shard(path: str) -> list[SynthSample]:
    with np.load(path, allow_pickle=False) as z:
        images, cells, offsets = z["images"], z["cells"], z["offsets"]
    return [SynthSample(images[i], cells[offsets[i]:offsets[i + 1]].astype(np.float32).reshape(-1, 5))
            for i in range(len(images))]


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------

_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    g = _GRID_CACHE.get(size)
    if g is None:
        ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
        g = (xs, ys)
        _GRID_CACHE[size] = g
    return g


_UV_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _uv(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalised image coordinates in [-0.5, 0.5)."""
    g = _UV_CACHE.get(size)
    if g is None:
        X, Y = _grid(size)
        g = (X / size - 0.5, Y / size - 0.5)
        _UV_CACHE[size] = g
    return g


def _lu(rng, lo, hi):
    """Log-uniform."""
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _smooth_noise(rng, h, w, cells_across: float) -> np.ndarray:
    """Smooth value noise in about [-1, 1] with ``cells_across`` blobs across the width."""
    gw = max(2, int(round(cells_across)) + 2)
    gh = max(2, int(round(cells_across * h / max(w, 1))) + 2)
    small = (rng.random((gh, gw), dtype=np.float32) * 2 - 1)
    mid = cv2.resize(small, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(mid, (w, h), interpolation=cv2.INTER_LINEAR)


def _splat(xs, ys, amps, h, w) -> np.ndarray:
    """Bilinear splat of weighted points into an (h, w) float32 image (index coordinates)."""
    if len(xs) == 0:
        return np.zeros((h, w), np.float32)
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0, y0 = x0[ok], y0[ok]
    fx = (xs[ok] - x0).astype(np.float64)
    fy = (ys[ok] - y0).astype(np.float64)
    a = np.asarray(amps, np.float64)[ok]
    idx = y0 * w + x0
    out = np.bincount(np.concatenate([idx, idx + 1, idx + w, idx + w + 1]),
                      weights=np.concatenate([a * (1 - fx) * (1 - fy), a * fx * (1 - fy),
                                              a * (1 - fx) * fy, a * fx * fy]),
                      minlength=h * w)
    return out.reshape(h, w).astype(np.float32)


def _dot_kernel(radius: float, power: float, skirt: float, ss: int = 4) -> np.ndarray:
    """Anti-aliased dome height profile with peak 1 (supersampled then area-averaged)."""
    rad = int(math.ceil(radius * 1.9)) + 1
    n = 2 * rad + 1
    f = (np.arange(n * ss, dtype=np.float32) + 0.5) / ss - n / 2.0
    yy, xx = np.meshgrid(f, f, indexing="ij")
    r2 = (xx * xx + yy * yy) / (radius * radius)
    dome = np.clip(1.0 - r2, 0.0, None) ** power
    k = dome + skirt * np.exp(-r2 / (2 * 1.1 ** 2))
    k = cv2.resize(k, (n, n), interpolation=cv2.INTER_AREA)
    return (k / k.max()).astype(np.float32)


def _english_stream(rng, n: int, mode: str) -> np.ndarray:
    """A stream of >= n cells (bits, 0 = blank) of words separated by blanks.

    mode: 'text' (English letter frequencies with signs and punctuation),
          'random' (uniform 1..63 patterns in words), 'mixed'."""
    k = max(4, n // 3 + 4)
    wl = 1 + rng.poisson(3.6, size=k)                     # letters per word
    u = rng.random((k, 4))
    if mode == "random":
        wtype = np.full(k, 3)
    else:
        wtype = np.where(u[:, 0] < 0.08, 1, 0)            # capitalised
        wtype = np.where(u[:, 1] < 0.05, 2, wtype)        # number
        if mode == "mixed":
            wtype = np.where(u[:, 2] < 0.35, 3, wtype)    # random-pattern word
    wl = np.where(wtype == 2, 1 + rng.integers(0, 4, size=k), wl)
    punct = (u[:, 3] < 0.15) & (wtype != 3)
    prefix = (wtype == 1) | (wtype == 2)
    gap = 1 + (rng.random(k) < 0.04)                      # mostly one blank cell
    ln = wl + prefix + punct + gap
    total = int(ln.sum())
    starts = np.concatenate([[0], np.cumsum(ln)[:-1]])
    wid = np.repeat(np.arange(k), ln)
    pos = np.arange(total) - starts[wid]
    L = ln[wid]
    letters = LETTER_BITS[np.searchsorted(LETTER_CDF, rng.random(total) * 0.999999)]
    digits = LETTER_BITS[rng.integers(0, 10, size=total)]
    randp = rng.integers(1, 64, size=total)
    punc = PUNCT_BITS[np.searchsorted(PUNCT_CDF, rng.random(total) * 0.999999)]
    t = wtype[wid]
    code = np.where(t == 3, randp, np.where(t == 2, digits, letters))
    is_prefix = prefix[wid] & (pos == 0)
    code = np.where(is_prefix, np.where(t == 2, NUMBER_SIGN, CAPITAL_SIGN), code)
    is_punct = punct[wid] & (pos == L - gap[wid] - 1)
    code = np.where(is_punct, punc, code)
    code = np.where(pos >= L - gap[wid], 0, code)
    if total < n:
        code = np.concatenate([code, _english_stream(rng, n - total, mode)])
    return code.astype(np.int32)


def _random_text(rng, n):
    idx = rng.integers(0, len(_ALPHABET), size=n)
    return "".join(_ALPHABET[i] for i in idx)


# ----------------------------------------------------------------------------------------
# Renderer
# ----------------------------------------------------------------------------------------

class _Renderer:
    def __init__(self, rng: np.random.Generator, size: int, cfg: SynthConfig):
        self.rng = rng
        self.size = size
        self.cfg = cfg
        self.info: dict = {}     # key parameters, returned in the debug dict

    # -------------------------------------------------------------- geometry
    def _setup_geometry(self):
        rng, size, cfg = self.rng, self.size, self.cfg
        c = size / 2.0
        if cfg.geometry:
            th = math.radians(rng.uniform(-10, 10))
            kmax = 0.12 / (size / 2.0)
            kx, ky = rng.uniform(-kmax, kmax) * (rng.random() < 0.7), rng.uniform(-kmax, kmax) * (rng.random() < 0.7)
            s = rng.uniform(0.97, 1.03)
            cs, sn = math.cos(th) * s, math.sin(th) * s
            T1 = np.array([[1, 0, -c], [0, 1, -c], [0, 0, 1]], np.float64)
            R = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]], np.float64)
            K = np.array([[1, 0, 0], [0, 1, 0], [kx, ky, 1]], np.float64)
            T2 = np.array([[1, 0, c], [0, 1, c], [0, 0, 1]], np.float64)
            H = T2 @ K @ R @ T1
            curl = rng.random() < 0.6
            self.disp = dict(
                bx=rng.uniform(-0.02, 0.02) if curl else 0.0,
                by=rng.uniform(-0.04, 0.04) if curl else 0.0,
                u0=rng.uniform(-0.6, 0.6), v0=rng.uniform(-0.6, 0.6),
                wx=rng.uniform(0, 0.005), wy=rng.uniform(0, 0.006),
                fx=rng.uniform(0.4, 1.6), fy=rng.uniform(0.4, 1.6),
                px=rng.uniform(0, 2 * math.pi), py=rng.uniform(0, 2 * math.pi))
        else:
            H = np.eye(3)
            self.disp = None
        self.H = H
        self.Hinv = np.linalg.inv(H)

    def _D(self, qx, qy):
        """Page-curl displacement (page px) as a function of output index coordinates."""
        p = self.disp
        if p is None:
            return 0.0 * qx, 0.0 * qy
        s = self.size
        u = qx / s - 0.5
        v = qy / s - 0.5
        return self._dx_of_v(v, s), self._dy_of_u(u, s)

    def _dx_of_v(self, v, s):
        p = self.disp
        return p["bx"] * (v - p["v0"]) ** 2 * s + p["wx"] * s * np.sin(2 * np.pi * p["fx"] * v + p["px"])

    def _dy_of_u(self, u, s):
        p = self.disp
        return p["by"] * (u - p["u0"]) ** 2 * s + p["wy"] * s * np.sin(2 * np.pi * p["fy"] * u + p["py"])

    def _remap_maps(self):
        """Remap maps (canvas index coordinates) for every output pixel, float32."""
        size = self.size
        X, Y = _grid(size)
        a, b, c, d, e, f, g, h, i = (float(v) for v in self.Hinv.ravel())
        w = g * X + h * Y + i
        rw = 1.0 / w
        mx = (a * X + b * Y + c) * rw
        my = (d * X + e * Y + f) * rw
        t = (np.arange(size, dtype=np.float32) / size - 0.5)
        mx += (self._dx_of_v(t, size) - self.ox).astype(np.float32)[:, None]
        my += (self._dy_of_u(t, size) - self.oy).astype(np.float32)[None, :]
        return mx, my

    def _out_to_page(self, qx, qy):
        a, b, c, d, e, f, g, h, i = (float(v) for v in self.Hinv.ravel())
        w = g * qx + h * qy + i
        px = (a * qx + b * qy + c) / w
        py = (d * qx + e * qy + f) / w
        dx, dy = self._D(qx, qy)
        return px + dx, py + dy

    def page_to_out(self, px, py):
        """Forward map of page points to output index coordinates (inverse of the remap)."""
        H = self.H
        px = np.asarray(px, np.float64)
        py = np.asarray(py, np.float64)

        def hom(x, y):
            w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
            return (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w

        qx, qy = hom(px, py)
        if self.disp is not None:
            for _ in range(6):
                dx, dy = self._D(qx, qy)
                qx, qy = hom(px - dx, py - dy)
        return qx, qy

    # -------------------------------------------------------------- main
    def run(self):
        rng, size, cfg = self.rng, self.size, self.cfg
        self._setup_geometry()
        negative = rng.random() < cfg.negative_prob
        clutter = cfg.clutter

        # Scale.
        box_h = _lu(rng, *cfg.box_h_range)
        d = box_h / BOX_H_RATIO
        self.d = d
        slate = clutter and rng.random() < 0.25          # handwritten (slate / Perkins) messiness
        dot_r = 0.5 * d * rng.uniform(0.6, 0.85)
        if slate:
            dot_r *= rng.uniform(0.95, 1.2)

        # Canvas (page coordinates) covering the output footprint.
        pad = int(math.ceil(dot_r * 2.2)) + 6
        e = np.linspace(0, size - 1, 9)
        qx = np.concatenate([e, e, np.zeros(9), np.full(9, size - 1.0)])
        qy = np.concatenate([np.zeros(9), np.full(9, size - 1.0), e, e])
        fx, fy = self._out_to_page(qx, qy)
        ox = int(math.floor(fx.min())) - pad
        oy = int(math.floor(fy.min())) - pad
        W = int(math.ceil(fx.max())) + pad - ox + 1
        Hc = int(math.ceil(fy.max())) + pad - oy + 1
        self.ox, self.oy = ox, oy
        x_lo, x_hi, y_lo, y_hi = ox, ox + W, oy, oy + Hc

        # Page rectangle (page coords); by default the paper fills everything.
        big = 1e6
        page = [-big, -big, big, big]   # left, top, right, bottom
        neg_kind = None
        if negative:
            neg_kind = rng.choice(["blank", "print", "table", "skin", "dimples", "scribble"],
                                  p=[0.2, 0.25, 0.1, 0.15, 0.2, 0.1])
        if clutter and (rng.random() < 0.25 or neg_kind == "table"):
            sides = rng.permutation(4)[: (1 if rng.random() < 0.75 else 2)]
            for sd in sides:
                f = rng.uniform(0.05, 0.4)
                if sd == 0:
                    page[0] = x_lo + pad + f * (W - 2 * pad)
                elif sd == 1:
                    page[1] = y_lo + pad + f * (Hc - 2 * pad)
                elif sd == 2:
                    page[2] = x_hi - pad - f * (W - 2 * pad)
                else:
                    page[3] = y_hi - pad - f * (Hc - 2 * pad)
            if neg_kind == "table":
                page = [x_hi + 10, y_hi + 10, x_hi + 20, y_hi + 20]   # no paper in view

        # Braille layout geometry.
        ddx = d * rng.uniform(0.96, 1.04)
        ddy = d * rng.uniform(0.96, 1.04)
        pitch = d * rng.uniform(2.35, 2.75)
        interline_text = clutter and rng.random() < 0.2
        if interline_text:
            line_pitch = d * rng.uniform(5.0, 6.5)
        else:
            line_pitch = d * rng.uniform(3.8, 4.8)
        if slate:
            line_pitch *= rng.uniform(1.0, 1.15)

        front = []   # (xs, ys, amps, cells...)
        cells_page = None
        if not negative:
            cells_page, fdots = self._layout(page, (x_lo, y_lo, x_hi, y_hi), ddx, ddy, pitch, line_pitch,
                                             slate, front=True)
            front = fdots
        back = None
        two_sided = clutter and (rng.random() < 0.5 or neg_kind == "dimples")
        if two_sided:
            if rng.random() < 0.5:
                boff = (rng.uniform(-0.5, 0.5) * pitch, line_pitch * rng.uniform(0.4, 0.6))
            else:
                boff = (pitch * rng.uniform(0.25, 0.75), d * rng.uniform(-1.0, 1.0))
            _, back = self._layout(page, (x_lo, y_lo, x_hi, y_hi), ddx, ddy, pitch, line_pitch,
                                   slate, front=False, offset=boff)

        # ---------------------------------------------------------------- height field
        relief = _lu(rng, 0.7, 1.7) if cfg.random_light else 1.0
        H0 = dot_r * rng.uniform(0.45, 0.85) * relief if cfg.random_light else dot_r * 0.6
        kern = _dot_kernel(dot_r, rng.uniform(0.8, 1.6) if cfg.random_light else 1.0,
                           rng.uniform(0.0, 0.2))
        xs_l, ys_l, am_l = [], [], []
        if len(front):
            xs_l.append(front[0] - ox); ys_l.append(front[1] - oy); am_l.append(front[2])
        if back is not None and len(back[0]):
            bamp = -rng.uniform(0.3, 0.95)
            xs_l.append(back[0] - ox); ys_l.append(back[1] - oy); am_l.append(back[2] * bamp)
        if xs_l:
            imp = _splat(np.concatenate(xs_l), np.concatenate(ys_l), np.concatenate(am_l), Hc, W)
            hdots = cv2.filter2D(imp, -1, kern, borderType=cv2.BORDER_CONSTANT)
        else:
            hdots = np.zeros((Hc, W), np.float32)
        # Front-side relief (dimples are negative, so the positive part is the front).
        ffront = np.maximum(hdots, 0.0) if len(front) else None
        height = hdots * H0

        # Paper relief: grain, fibres, cockling.
        g = None
        if clutter or cfg.photometric:
            g = rng.random((Hc, W), dtype=np.float32) - 0.5
            grain_amp = _lu(rng, 0.005, 0.06)
            gb = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.5, 0.9))
            height += gb * grain_amp
            if rng.random() < 0.5:     # paper fibres: noise smeared along one direction
                kl = int(rng.integers(4, 11))
                ksz = (kl, 1) if rng.random() < 0.5 else (1, kl)
                fib = cv2.blur(cv2.blur(g, ksz), ksz)
                height += fib * _lu(rng, 0.05, 0.4)
            height += _smooth_noise(rng, Hc, W, rng.uniform(2, 6)) * rng.uniform(0, 3.0)
        # Page sits on the table: slight step at the page edge.
        page_mask = None
        if page[0] > -big or page[1] > -big or page[2] < big or page[3] < big:
            page_mask = np.zeros((Hc, W), np.float32)
            l, t, r, b = page
            def cl(v, hi):
                return int(round(min(max(v, -5.0), hi + 5.0)))
            cv2.rectangle(page_mask, (cl(l - ox, W), cl(t - oy, Hc)), (cl(r - ox, W), cl(b - oy, Hc)), 1.0, -1)
            page_mask = cv2.GaussianBlur(page_mask, (0, 0), 0.7)
            height += page_mask * rng.uniform(0.5, 3.0)
        # Creases.
        if clutter and rng.random() < 0.2:
            cr = np.zeros((Hc, W), np.float32)
            for _ in range(rng.integers(1, 3)):
                p1 = (int(rng.uniform(0, W)), int(rng.uniform(0, Hc)))
                ang = rng.uniform(0, math.pi)
                L = 2 * (W + Hc)
                p0 = (int(p1[0] - L * math.cos(ang)), int(p1[1] - L * math.sin(ang)))
                p2 = (int(p1[0] + L * math.cos(ang)), int(p1[1] + L * math.sin(ang)))
                cv2.line(cr, p0, p2, float(rng.choice([-1, 1]) * rng.uniform(1.0, 4.0)),
                         int(rng.integers(1, 3)), cv2.LINE_AA)
            height += cv2.GaussianBlur(cr, (0, 0), rng.uniform(1.0, 4.0))

        # ---------------------------------------------------------------- albedo
        paper = rng.uniform(0.55, 0.95) if clutter else 0.85
        alb = np.full((Hc, W), paper, np.float32)
        if clutter or cfg.photometric:
            alb *= 1 + _smooth_noise(rng, Hc, W, rng.uniform(1.5, 8)) * rng.uniform(0, 0.06)
            alb *= 1 + (g if g is not None else 0.0) * rng.uniform(0, 0.06)
        if ffront is not None and cfg.random_light:
            alb *= 1 + ffront * rng.uniform(-0.06, 0.1)
        if clutter:
            ink = np.zeros((Hc, W), np.uint8)
            drew = False
            if interline_text and not negative:
                drew |= self._interline_text(ink, cells_page, line_pitch, box_h)
            ink_strength = rng.uniform(0.15, 0.85)
            if neg_kind == "print":
                drew |= self._random_text(ink, W, Hc, box_h, dense=True)
            elif rng.random() < 0.06:        # stray print over the Braille: lighter and smaller
                drew |= self._random_text(ink, W, Hc, box_h * 0.6, dense=False)
                ink_strength = rng.uniform(0.1, 0.5)
            if rng.random() < 0.1 or neg_kind == "scribble":
                drew |= self._scribbles(ink, W, Hc, d)
            if drew:
                inkf = ink.astype(np.float32) * (1.0 / 255)
                inkf = cv2.GaussianBlur(inkf, (0, 0), rng.uniform(0.3, 0.9))
                alb *= 1 - inkf * ink_strength
        if page_mask is not None:
            bg = rng.uniform(0.05, 0.8)
            kind = rng.integers(0, 3)
            if kind == 0:     # wood-ish grain
                n = rng.random((Hc, W), dtype=np.float32)
                kl = int(rng.integers(15, 61))
                tex = cv2.blur(cv2.blur(n, (kl, 1)), (kl, 2))
                tex = (tex - tex.mean()) / (tex.std() + 1e-6)
                bgt = bg * (1 + 0.15 * tex)
            elif kind == 1:   # cloth / plain
                bgt = bg * (1 + (rng.random((Hc, W), dtype=np.float32) - 0.5) * 0.15)
            else:
                bgt = bg * (1 + _smooth_noise(rng, Hc, W, rng.uniform(2, 10)) * 0.25)
            # Paper casts a little shadow onto the table.
            kb = int(rng.integers(5, 21))
            sh = cv2.blur(cv2.blur(page_mask, (kb, kb)), (kb, kb))
            bgt = bgt * (1 - 0.5 * sh)
            alb = alb * page_mask + bgt.astype(np.float32) * (1 - page_mask)

        # ---------------------------------------------------------------- shading
        if cfg.random_light:
            az = rng.uniform(0, 2 * math.pi)
            r = rng.random()
            el = math.radians(rng.uniform(12, 35) if r < 0.6 else rng.uniform(35, 60) if r < 0.9
                              else rng.uniform(60, 75))
            amb = rng.uniform(0.25, 0.6) if rng.random() < 0.85 else rng.uniform(0.1, 0.25)
        else:
            az = math.radians(225.0)      # light from the top left (image y points down)
            el = math.radians(35.0)
            amb = 0.35
        if cfg.random_light and el > math.radians(45):
            # Near-overhead light shows little relief; real photos where dots are readable at
            # all have deep dots then. Keep labelled dots visible.
            height *= 1.0 + (math.degrees(el) - 45) / 30.0
        lx, ly, lz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
        gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
        gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
        inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
        ndl = (lz - lx * gx - ly * gy) * inv
        direct = np.maximum(ndl, 0.0) * (1.0 / lz)
        # Grazing light would make lit slopes many times brighter than the paper; real paper
        # scatters and the camera compresses highlights, so compress above the paper level.
        over = np.maximum(direct - 1.0, 0.0)
        direct = direct - over + np.log1p(over * 1.5) * (1 / 1.5)
        # Cast shadows (ray march toward the light).
        if el < math.radians(60):
            ux, uy = math.cos(az), math.sin(az)
            tn = math.tan(el)
            occl = None
            for tf in (0.25, 0.5, 0.8, 1.15, 1.6):
                t = tf * dot_r
                M = np.float32([[1, 0, t * ux], [0, 1, t * uy]])
                sh = cv2.warpAffine(height, M, (W, Hc), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
                o = sh - height - t * tn
                occl = o if occl is None else np.maximum(occl, o)
            soft = 0.2 * max(H0, 0.3)
            shadow = np.clip(occl * (1.0 / soft), 0.0, 1.0)
            shadow = cv2.GaussianBlur(shadow, (0, 0), max(0.5, 0.3 * dot_r))
            direct *= 1.0 - shadow * (rng.uniform(0.3, 0.75) if cfg.random_light else 0.6)
        # Ambient occlusion around the dot bases.
        if ffront is not None or back is not None:
            kb = max(3, int(round(dot_r * 2)) | 1)
            hb = cv2.blur(height, (kb, kb))
            ao = 1.0 - np.clip(hb - height, 0, None) * (rng.uniform(0.0, 0.4) / max(H0, 0.3))
        else:
            ao = 1.0
        # Hand / phone shadows: soft blobs that remove direct light.
        vhand = 1.0
        if clutter and rng.random() < 0.3:
            sm = np.zeros((Hc // 8 + 2, W // 8 + 2), np.float32)
            for _ in range(rng.integers(1, 4)):
                cxs, cys = rng.uniform(-0.2, 1.2) * sm.shape[1], rng.uniform(-0.2, 1.2) * sm.shape[0]
                ax = rng.uniform(0.2, 0.7) * sm.shape[1]
                ay = rng.uniform(0.2, 0.7) * sm.shape[0]
                cv2.ellipse(sm, (int(cxs), int(cys)), (int(ax), int(ay)), rng.uniform(0, 180), 0, 360, 1.0, -1)
            sm = cv2.GaussianBlur(sm, (0, 0), rng.uniform(1.5, 5))
            vhand = 1.0 - cv2.resize(sm, (W, Hc), interpolation=cv2.INTER_LINEAR) * rng.uniform(0.3, 0.9)
        shade = amb + (1 - amb) * direct * vhand
        img = alb * ao * shade
        if cfg.random_light and rng.random() < 0.4:
            hx, hy, hz = lx, ly, lz + 1.0
            hn = math.sqrt(hx * hx + hy * hy + hz * hz)
            ndh = np.maximum((hz - hx * gx - hy * gy) * inv / hn, 0)
            img = img + rng.uniform(0.05, 0.3) * ndh ** rng.uniform(8, 40) * vhand
        img = img.astype(np.float32)

        # ---------------------------------------------------------------- warp to output
        if cfg.geometry:
            mx, my = self._remap_maps()
            out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            out = img[-oy:-oy + size, -ox:-ox + size].copy()

        # ---------------------------------------------------------------- labels
        cells, dots_dbg = self._labels(cells_page)

        # ---------------------------------------------------------------- fingers
        if clutter and (rng.random() < 0.1 or neg_kind == "skin"):
            fmask = self._finger(out, lx, ly, az)
            if len(cells):
                ix = np.clip((cells[:, 0]).astype(int), 0, size - 1)
                iy = np.clip((cells[:, 1]).astype(int), 0, size - 1)
                keep = fmask[iy, ix] < 0.3
                cells, dots_dbg = cells[keep], dots_dbg[keep]

        # ---------------------------------------------------------------- camera
        img8 = self._camera(out) if cfg.photometric else self._tone_clean(out)
        sample = SynthSample(img8, cells.astype(np.float32).reshape(-1, 5))
        self.info.update(d=d, dot_r=dot_r, relief=relief, H0=H0, elevation_deg=math.degrees(el), ambient=amb,
                         slate=slate, two_sided=two_sided)
        return sample, {"dots": dots_dbg, "negative": bool(negative), "neg_kind": neg_kind, "info": self.info}

    # -------------------------------------------------------------- layout
    def _layout(self, page, canvas, ddx, ddy, pitch, line_pitch, slate, front=True, offset=(0.0, 0.0)):
        """Places Braille lines. Returns (cells, dots):
        cells: dict of arrays for labelled front cells (page coords), or None for the back side.
        dots: (xs, ys, amps) of raised dots in page coords."""
        rng, d = self.rng, self.d
        x_lo, y_lo, x_hi, y_hi = canvas
        big = 1e5
        l, t, r, b = page
        rad = d * 2.5
        # Left / top start of the cell grid.
        if l > -big:
            x0 = l + pitch * rng.uniform(1.0, 3.5)
        else:
            x0 = x_lo - pitch * rng.uniform(0.0, 1.0) - rad
        if t > -big:
            y0 = t + line_pitch * rng.uniform(0.6, 2.0)
        else:
            y0 = y_lo - line_pitch * rng.uniform(0.0, 1.0) - rad
        x0 += offset[0]
        y0 += offset[1]
        x_end = min(x_hi + rad, r - pitch * rng.uniform(0.8, 2.5) if r < big else big)
        y_end = min(y_hi + rad, b - line_pitch * rng.uniform(0.5, 1.5) if b < big else big)
        if not front:
            # The back side uses the mirrored page; its margins differ a little.
            x0 -= pitch * rng.integers(0, 2)
        n_cols = int(max(0, (x_end - x0) // pitch))
        n_lines = int(max(0, (y_end - y0) // line_pitch) + 1)
        if n_cols <= 0 or n_lines <= 0 or y0 > y_end:
            return (None if not front else self._empty_cells()), (np.zeros(0), np.zeros(0), np.zeros(0))

        # Per-page messiness.
        if slate:
            s_dot, s_cell, s_line, s_amp = rng.uniform(0.04, 0.12), rng.uniform(0.03, 0.1), rng.uniform(0.05, 0.25), 0.2
            slope_max, wave = 0.015, rng.uniform(0.0, 0.3)
        else:
            s_dot, s_cell, s_line, s_amp = rng.uniform(0.0, 0.035), rng.uniform(0.0, 0.03), rng.uniform(0.0, 0.06), 0.06
            slope_max, wave = 0.003, 0.0
        if not self.cfg.clutter:
            s_dot, s_cell, s_line, s_amp, slope_max, wave = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        # Line lengths in cells.
        starts = np.where(rng.random(n_lines) < 0.12, 2, 0)
        ends = np.full(n_lines, n_cols)
        rag = rng.random(n_lines) < 0.3
        ends = np.where(rag, np.maximum(starts + 1, (n_cols * rng.uniform(0.15, 0.95, n_lines)).astype(int)), ends)
        blank = rng.random(n_lines) < 0.05
        ends = np.where(blank, starts, ends)
        counts = np.maximum(ends - starts, 0)
        total = int(counts.sum())
        if total == 0:
            return (None if not front else self._empty_cells()), (np.zeros(0), np.zeros(0), np.zeros(0))
        mode = rng.choice(["text", "random", "mixed"], p=[0.55, 0.25, 0.2])
        bits = _english_stream(rng, total, mode)[:total]

        line_id = np.repeat(np.arange(n_lines), counts)
        col = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends) if e > s])
        line_y = y0 + np.arange(n_lines) * line_pitch + rng.normal(0, s_line * d, n_lines)
        slope = rng.uniform(-slope_max, slope_max, n_lines)
        wph = rng.uniform(0, 2 * math.pi, n_lines)
        cx0 = x0 + col * pitch + rng.normal(0, s_cell * d, total)
        rel = cx0 - x0
        cy0 = line_y[line_id] + slope[line_id] * rel + wave * d * np.sin(rel / (6 * pitch) + wph[line_id]) \
            + rng.normal(0, s_cell * d, total)
        ang = np.arctan(slope[line_id] + (wave * d / (6 * pitch)) * np.cos(rel / (6 * pitch) + wph[line_id]))
        ca, sa = np.cos(ang), np.sin(ang)

        # Keep cells near the canvas only.
        near = (cx0 > x_lo - rad - 2 * d) & (cx0 < x_hi + rad) & (cy0 > y_lo - rad - 3 * d) & (cy0 < y_hi + rad)
        nz = bits > 0
        sel = near & nz
        bits_s, cx_s, cy_s, ca_s, sa_s = bits[sel], cx0[sel], cy0[sel], ca[sel], sa[sel]

        # Dots (dot 1 at (cx, cy)), rotated with the line.
        raised = ((bits_s[:, None] >> np.arange(6)[None, :]) & 1).astype(bool)
        lxo = DOT_COL[None, :] * ddx
        lyo = DOT_ROW[None, :] * ddy
        dxs = cx_s[:, None] + ca_s[:, None] * lxo - sa_s[:, None] * lyo
        dys = cy_s[:, None] + sa_s[:, None] * lxo + ca_s[:, None] * lyo
        nd = int(raised.sum())
        xs = dxs[raised] + rng.normal(0, s_dot * d, nd)
        ys = dys[raised] + rng.normal(0, s_dot * d, nd)
        amps = np.clip(1.0 + rng.normal(0, s_amp, nd), 0.3, 1.5)
        dots = (xs, ys, amps)
        if not front:
            return None, dots
        # Grid centre and box corners in page coordinates.
        gcx = cx_s + ca_s * (0.5 * ddx) - sa_s * ddy
        gcy = cy_s + sa_s * (0.5 * ddx) + ca_s * ddy
        hw = 0.5 * (ddx + 2 * BOX_MARGIN * d)
        hh = 0.5 * (2 * ddy + 2 * BOX_MARGIN * d)
        corners = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append((gcx + ca_s * sx * hw - sa_s * sy * hh, gcy + sa_s * sx * hw + ca_s * sy * hh))
        cells = dict(bits=bits_s, gcx=gcx, gcy=gcy, corners=corners, dotx=dxs, doty=dys,
                     line=line_id[sel])
        return cells, dots

    def _empty_cells(self):
        z = np.zeros(0)
        return dict(bits=z.astype(np.int32), gcx=z, gcy=z, corners=[(z, z)] * 4, dotx=np.zeros((0, 6)),
                    doty=np.zeros((0, 6)), line=z.astype(int))

    def _labels(self, cp):
        size = self.size
        if cp is None or len(cp["bits"]) == 0:
            return np.zeros((0, 5), np.float32), np.zeros((0, 6, 2), np.float32)
        n = len(cp["bits"])
        allx = np.concatenate([cp["gcx"][:, None]] + [c[0][:, None] for c in cp["corners"]] + [cp["dotx"]], 1)
        ally = np.concatenate([cp["gcy"][:, None]] + [c[1][:, None] for c in cp["corners"]] + [cp["doty"]], 1)
        qx, qy = self.page_to_out(allx, ally)          # (n, 1 + 4 + 6)
        cx, cy = qx[:, 0], qy[:, 0]
        inside = (cx + 0.5 >= 0) & (cx + 0.5 < size) & (cy + 0.5 >= 0) & (cy + 0.5 < size)
        w = qx[:, 1:5].max(1) - qx[:, 1:5].min(1)
        h = qy[:, 1:5].max(1) - qy[:, 1:5].min(1)
        dqx, dqy = qx[:, 5:], qy[:, 5:]
        assert dqx.shape == (n, 6)
        cells = np.stack([cx + 0.5, cy + 0.5, w, h, cp["bits"].astype(np.float64)], 1)[inside]
        dots = np.stack([dqx + 0.5, dqy + 0.5], -1)[inside]
        return cells.astype(np.float32), dots.astype(np.float32)

    # -------------------------------------------------------------- ink
    def _interline_text(self, ink, cp, line_pitch, box_h):
        if cp is None or len(cp["bits"]) == 0:
            return False
        rng = self.rng
        ox, oy = self.ox, self.oy
        lines = np.unique(cp["line"])
        th = box_h * rng.uniform(0.35, 0.6)
        font = int(rng.choice(_HERSHEY[:4]))
        scale = th / 22.0
        thick = max(1, int(round(th / 10)))
        spacing = rng.uniform(1.0, 2.5)
        for ln in lines:
            m = cp["line"] == ln
            y = float(np.median(cp["gcy"][m])) + box_h * 0.5 + (line_pitch - box_h) * 0.5 + th * 0.5
            x = float(cp["gcx"][m].min())
            s = _random_text(rng, int(rng.integers(8, 40)))
            s = (" " * int(spacing)).join(s) if spacing > 1.6 else s
            cv2.putText(ink, s, (int(x - ox), int(y - oy)), font, scale, 255, thick, cv2.LINE_AA)
        return True

    def _random_text(self, ink, W, Hc, box_h, dense=False):
        rng = self.rng
        n = int(rng.integers(8, 25)) if dense else int(rng.integers(1, 6))
        th = box_h * rng.uniform(0.3, 0.9)
        font = int(rng.choice(_HERSHEY))
        lp = th * rng.uniform(1.6, 2.6)
        y = rng.uniform(0, lp)
        x0 = rng.uniform(-50, W * 0.3)
        for i in range(n):
            if dense:
                yy = y + i * lp
            else:
                yy = rng.uniform(0, Hc)
            s = _random_text(rng, int(rng.integers(10, 60)))
            cv2.putText(ink, s, (int(x0), int(yy)), font, th / 22.0, 255,
                        max(1, int(round(th / 12))), cv2.LINE_AA)
        return True

    def _scribbles(self, ink, W, Hc, d):
        rng = self.rng
        for _ in range(int(rng.integers(2, 10))):
            n = int(rng.integers(15, 60))
            a = rng.uniform(0, 2 * math.pi)
            da = np.cumsum(rng.normal(0, 0.6, n))
            step = d * rng.uniform(0.3, 0.8)
            drift = rng.uniform(-0.3, 0.3)
            px = rng.uniform(0, W) + np.cumsum(step * np.cos(da + a) + step * 0.8)
            py = rng.uniform(0, Hc) + np.cumsum(step * np.sin(da + a) * 1.5 + drift)
            pts = np.stack([px, py], 1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(ink, [pts], False, int(rng.integers(90, 255)), 1, cv2.LINE_AA)
        return True

    # -------------------------------------------------------------- finger
    def _finger(self, out, lx, ly, az):
        """Draws a finger / skin blob over the output (linear intensity). Returns its mask."""
        rng, size = self.rng, self.size
        m = np.zeros((size, size), np.uint8)
        side = rng.integers(0, 4)
        t = rng.uniform(0.1, 0.9) * size
        base = [(t, size + 40), (t, -40), (-40, t), (size + 40, t)][side]
        tip = (rng.uniform(0.2, 0.8) * size, rng.uniform(0.2, 0.8) * size)
        wdt = int(rng.uniform(0.12, 0.3) * size)
        cv2.line(m, (int(base[0]), int(base[1])), (int(tip[0]), int(tip[1])), 255, wdt)
        cv2.circle(m, (int(tip[0]), int(tip[1])), wdt // 2, 255, -1)
        mf = m.astype(np.float32) / 255.0
        soft = cv2.GaussianBlur(mf, (0, 0), max(1.0, wdt * 0.25))
        alpha = cv2.GaussianBlur(mf, (0, 0), rng.uniform(0.8, 2.5))
        # Soft shadow on the page, cast away from the light.
        off = wdt * rng.uniform(0.1, 0.4)
        M = np.float32([[1, 0, -math.cos(az) * off], [0, 1, -math.sin(az) * off]])
        sh = cv2.warpAffine(soft, M, (size, size))
        out *= (1 - rng.uniform(0.2, 0.6) * sh)
        level = float(np.mean(out)) * rng.uniform(0.6, 1.3)
        skin = level * (0.55 + 0.45 * np.sqrt(np.clip(soft, 0, 1)))
        skin *= 1 + (rng.random((size, size), dtype=np.float32) - 0.5) * 0.03
        out[:] = out * (1 - alpha) + skin * alpha
        return mf

    # -------------------------------------------------------------- camera
    def _tone_clean(self, out):
        g = out * (0.75 / max(float(out.mean()), 1e-4))
        g = np.clip(g, 0, 1) ** (1 / 2.2)
        return (g * 255 + 0.5).astype(np.uint8)

    def _camera(self, out):
        rng, size = self.rng, self.size
        u, v = _uv(size)
        # Light fall-off and vignetting.
        illum = 1 + rng.uniform(-0.35, 0.35) * u + rng.uniform(-0.35, 0.35) * v
        if rng.random() < 0.6:
            cxv, cyv = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
            illum = illum * (1 - rng.uniform(0, 0.5) * ((u - cxv) ** 2 + (v - cyv) ** 2) * 2)
        out = out * np.clip(illum, 0.2, None).astype(np.float32)
        # Optics.
        r = rng.random()
        self.info["blur"] = r
        if r < 0.65:
            out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.4))
        elif r < 0.8:
            L = rng.uniform(2, 6)
            k = np.zeros((9, 9), np.float32)
            a = rng.uniform(0, math.pi)
            cv2.line(k, (int(4 - L / 2 * math.cos(a)), int(4 - L / 2 * math.sin(a))),
                     (int(4 + L / 2 * math.cos(a)), int(4 + L / 2 * math.sin(a))), 1.0, 1, cv2.LINE_AA)
            out = cv2.filter2D(out, -1, k / k.sum())
        elif r < 0.9:
            out = cv2.GaussianBlur(out, (0, 0), rng.uniform(1.4, 2.2))
        # Exposure.
        r = rng.random()
        target = rng.uniform(0.6, 0.9) if r < 0.06 else rng.uniform(0.08, 0.15) if r < 0.12 else rng.uniform(0.15, 0.55)
        out = out * (target / max(float(out.mean()), 1e-4))
        self.info["exposure"] = target
        # Sensor noise (linear).
        read = _lu(rng, 0.0005, 0.007)
        shot = _lu(rng, 0.0001, 0.004)
        self.info["noise"] = (read, shot)
        # Unit-variance noise (uniform is much faster than normal; it is blurred by the
        # demosaic / JPEG anyway).
        noise = (rng.random((size, size), dtype=np.float32) - 0.5) * 3.4641
        if rng.random() < 0.3:   # chroma / demosaic blotches look like slightly blurred noise
            noise = cv2.GaussianBlur(noise, (0, 0), 0.7) * 1.3
        out = out + noise * np.sqrt(read * read + shot * np.clip(out, 0, None))
        # Tone curve.
        gam = 1.0 / rng.uniform(1.7, 2.5)
        c = rng.uniform(0.75, 1.3)
        lut = (np.linspace(0, 1, 1024, dtype=np.float32) ** gam - 0.5) * c + 0.5 + rng.uniform(-0.08, 0.08)
        out = lut[(np.clip(out, 0, 1) * 1023 + 0.5).astype(np.int32)]
        if rng.random() < 0.25:  # ISP sharpening
            out = out + rng.uniform(0.2, 0.7) * (out - cv2.GaussianBlur(out, (0, 0), rng.uniform(0.8, 1.6)))
        img = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
        # Colour path: tinted photo, colour JPEG, then grayscale.
        if rng.random() < 0.3:
            tint = rng.uniform(0.85, 1.15, 3).astype(np.float32)
            rgb = img[..., None].astype(np.float32) * tint[None, None, :]
            rgb += (rng.random((size, size, 3), dtype=np.float32) - 0.5) * rng.uniform(0, 8)
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            if rng.random() < 0.9:
                ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])
                rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            return cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        if rng.random() < 0.9:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return img
