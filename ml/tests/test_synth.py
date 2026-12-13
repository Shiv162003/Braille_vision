"""Tests for the synthetic Braille page generator (ml/braille_dots/synth.py)."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braille_dots import synth  # noqa: E402

SIZE = 320


def _dot_positions_from_box(cell):
    """Dot centres of an upright cell from its label box (only valid without geometry)."""
    cx, cy, w, h, _ = cell
    dx, dy = w / synth.BOX_W_RATIO, h / synth.BOX_H_RATIO
    return np.array([[cx + (k // 3 - 0.5) * dx, cy + (k % 3 - 1) * dy] for k in range(6)])


def _dot_signal(img, pts, radius):
    """Mean |pixel - background| in a small disc around each point (continuous coords)."""
    im = img.astype(np.float32)
    bg = float(np.median(im))
    out = []
    r = max(1, int(round(radius)))
    for x, y in pts:
        ix, iy = int(np.floor(x)), int(np.floor(y))
        y0, y1 = max(0, iy - r), min(im.shape[0], iy + r + 1)
        x0, x1 = max(0, ix - r), min(im.shape[1], ix + r + 1)
        out.append(np.abs(im[y0:y1, x0:x1] - bg).mean() if y1 > y0 and x1 > x0 else np.nan)
    return np.array(out)


def _check_dots(img, cells, dots):
    """Raised dots must stand out from the paper; unraised positions must not."""
    raised_sig, flat_sig, correct, total = [], [], 0, 0
    for cell, pts in zip(cells, dots):
        bits = int(cell[4])
        d = cell[3] / synth.BOX_H_RATIO
        inside = (pts[:, 0] >= 2) & (pts[:, 0] < SIZE - 2) & (pts[:, 1] >= 2) & (pts[:, 1] < SIZE - 2)
        sig = _dot_signal(img, pts, 0.3 * d)
        for k in range(6):
            if not inside[k]:
                continue
            (raised_sig if (bits >> k) & 1 else flat_sig).append(sig[k])
    raised_sig, flat_sig = np.array(raised_sig), np.array(flat_sig)
    assert len(raised_sig) > 20 and len(flat_sig) > 20
    thr = 0.5 * (np.median(raised_sig) + np.median(flat_sig))
    correct = (raised_sig > thr).sum() + (flat_sig <= thr).sum()
    total = len(raised_sig) + len(flat_sig)
    return np.median(raised_sig), np.median(flat_sig), correct / total


def test_shapes_dtypes_and_label_ranges():
    rng = np.random.default_rng(0)
    n_cells = 0
    for _ in range(40):
        s = synth.render_sample(rng, SIZE)
        assert isinstance(s, synth.SynthSample)
        assert s.image.dtype == np.uint8 and s.image.shape == (SIZE, SIZE)
        assert s.cells.dtype == np.float32 and s.cells.ndim == 2 and s.cells.shape[1] == 5
        if len(s.cells):
            cx, cy, w, h, bits = s.cells.T
            assert np.all((cx >= 0) & (cx < SIZE) & (cy >= 0) & (cy < SIZE)), "centres must lie in the image"
            assert np.all(bits == np.round(bits))
            assert np.all((bits >= 1) & (bits <= 63)), "blank cells must not be labelled"
            assert np.all((h > 15) & (h < 80)) and np.all((w > 9) & (w < 60))
            assert np.all(h > w)
        n_cells += len(s.cells)
    assert n_cells > 500


def test_other_sizes():
    s = synth.render_sample(np.random.default_rng(1), 256)
    assert s.image.shape == (256, 256)
    if len(s.cells):
        assert np.all((s.cells[:, :2] >= 0) & (s.cells[:, :2] < 256))


def test_clean_labels_match_rendered_dots():
    """No augmentation: the dots at the labelled positions (derived from the box alone) are
    raised exactly where the bits say so, which also pins the dot numbering."""
    rng = np.random.default_rng(2)
    cfg = synth.SynthConfig.clean()
    for _ in range(5):
        s, dbg = synth.render_sample_debug(rng, SIZE, cfg)
        assert len(s.cells) > 10
        cx, cy, w, h, _ = s.cells.T
        np.testing.assert_allclose(h / w, synth.BOX_H_RATIO / synth.BOX_W_RATIO, rtol=0.06)
        from_box = np.stack([_dot_positions_from_box(c) for c in s.cells])
        np.testing.assert_allclose(from_box, dbg["dots"], atol=0.75)
        on, off, acc = _check_dots(s.image, s.cells, from_box)
        assert on > 3 * off + 1, (on, off)
        assert acc > 0.97, acc


def test_labels_follow_geometric_augmentation():
    """Rotation, keystone and page curl on: the transformed dot positions still hit the dots,
    the label centre is the centre of the six transformed dot positions, and the box holds them."""
    rng = np.random.default_rng(3)
    cfg = synth.SynthConfig(geometry=True, photometric=False, clutter=False, random_light=False,
                            negative_prob=0.0, box_h_range=(28.0, 44.0))
    for _ in range(6):
        s, dbg = synth.render_sample_debug(rng, SIZE, cfg)
        dots = dbg["dots"]
        assert dots.shape == (len(s.cells), 6, 2)
        if len(s.cells) < 10:
            continue
        centre = dots.mean(1)
        np.testing.assert_allclose(centre, s.cells[:, :2], atol=0.5)
        span_x = dots[:, :, 0].max(1) - dots[:, :, 0].min(1)
        span_y = dots[:, :, 1].max(1) - dots[:, :, 1].min(1)
        assert np.all(s.cells[:, 2] > span_x) and np.all(s.cells[:, 3] > span_y)
        on, off, acc = _check_dots(s.image, s.cells, dots)
        assert on > 3 * off + 1, (on, off)
        assert acc > 0.95, acc


def test_negatives_have_no_cells():
    rng = np.random.default_rng(4)
    cfg = synth.SynthConfig(negative_prob=1.0)
    for _ in range(25):
        s, dbg = synth.render_sample_debug(rng, SIZE, cfg)
        assert dbg["negative"]
        assert s.cells.shape == (0, 5)


def test_negative_fraction_is_about_eight_percent():
    rng = np.random.default_rng(5)
    neg = sum(synth.render_sample_debug(rng, SIZE)[1]["negative"] for _ in range(250))
    assert 6 <= neg <= 40, neg


def test_deterministic_with_same_seed():
    a = synth.render_sample(np.random.default_rng(42))
    b = synth.render_sample(np.random.default_rng(42))
    c = synth.render_sample(np.random.default_rng(43))
    assert np.array_equal(a.image, b.image) and np.array_equal(a.cells, b.cells)
    assert not np.array_equal(a.image, c.image)


def test_shard_round_trip(tmp_path):
    path = str(tmp_path / "shard.npz")
    synth.generate_shard(path, 6, seed=7, size=SIZE)
    with np.load(path) as z:
        assert set(z.files) >= {"images", "cells", "offsets"}
        assert z["images"].shape == (6, SIZE, SIZE) and z["images"].dtype == np.uint8
        assert z["offsets"].shape == (7,) and z["offsets"][0] == 0
        assert z["cells"].shape == (int(z["offsets"][-1]), 5)
    loaded = synth.load_shard(path)
    rng = np.random.default_rng(7)
    expected = [synth.render_sample(rng, SIZE) for _ in range(6)]
    assert len(loaded) == 6
    for got, exp in zip(loaded, expected):
        assert np.array_equal(got.image, exp.image)
        assert got.cells.dtype == np.float32 and got.cells.shape == exp.cells.shape
        np.testing.assert_array_equal(got.cells, exp.cells)


def test_speed():
    rng = np.random.default_rng(8)
    for _ in range(3):
        synth.render_sample(rng)
    times = []
    for _ in range(30):
        t = time.perf_counter()
        synth.render_sample(rng)
        times.append(time.perf_counter() - t)
    # Typically about 15 ms on one core; loose bound for slow CI machines.
    assert np.median(times) < 0.06, np.median(times)


@pytest.mark.parametrize("bits,letter", [(1, "a"), (3, "b"), (9, "c"), (25, "d"), (58, "w"), (53, "z")])
def test_letter_table(bits, letter):
    assert synth.LETTER_BITS[ord(letter) - ord("a")] == bits
