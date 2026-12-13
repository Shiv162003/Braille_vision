import numpy as np

from braille_dots.decode import decode
from braille_dots.targets import make_targets, pack_targets


def test_shapes_and_empty():
    t = make_targets(np.zeros((0, 5), np.float32))
    assert t["heat"].shape == (80, 80, 1)
    assert t["dots"].shape == (80, 80, 6)
    assert t["size"].shape == (80, 80, 2)
    assert t["mask"].shape == (80, 80, 1)
    assert all(v.dtype == np.float32 for v in t.values())
    assert t["heat"].max() == 0 and t["mask"].sum() == 0
    assert pack_targets(t).shape == (80, 80, 10)


def test_single_cell_peak_dots_size_mask():
    cells = np.array([[101.0, 57.0, 24.0, 34.0, 0b101011]], np.float32)  # dots 1,2,4,6
    t = make_targets(cells)
    i, j = int(57 // 4), int(101 // 4)
    assert t["heat"][i, j, 0] == 1.0
    assert np.unravel_index(np.argmax(t["heat"][..., 0]), (80, 80)) == (i, j)
    assert t["heat"][..., 0].sum() > 1.5  # Gaussian fall-off around the peak
    assert t["mask"].sum() == 9
    assert np.all(t["mask"][i - 1:i + 2, j - 1:j + 2] == 1)
    np.testing.assert_array_equal(t["dots"][i, j], [1, 1, 0, 1, 0, 1])
    np.testing.assert_allclose(t["size"][i, j], [24 / 64, 34 / 64])
    np.testing.assert_array_equal(t["dots"][i + 1, j + 1], t["dots"][i, j])
    assert t["dots"][i + 2, j].sum() == 0


def test_targets_decode_round_trip():
    """Decoding the target itself recovers centres within ~1 px, exact patterns and sizes."""
    rng = np.random.default_rng(0)
    cells = []
    for r in range(5):
        for c in range(7):
            cells.append([20 + c * 40 + rng.uniform(-3, 3), 25 + r * 55 + rng.uniform(-3, 3), 22, 34,
                          int(rng.integers(1, 64))])
    cells = np.array(cells, np.float32)
    t = make_targets(cells)
    out = np.concatenate([t["heat"], t["dots"], t["size"]], -1)
    found = decode(out)
    assert len(found) == len(cells)
    for c in found:
        d = np.hypot(cells[:, 0] - c.cx, cells[:, 1] - c.cy)
        k = int(np.argmin(d))
        assert d[k] < 1.5
        assert c.bits == int(cells[k, 4])
        assert abs(c.w - 22) < 1e-3 and abs(c.h - 34) < 1e-3


def test_cells_outside_are_ignored():
    t = make_targets(np.array([[-5, 10, 20, 30, 1], [400, 10, 20, 30, 1]], np.float32))
    assert t["heat"].max() == 0
