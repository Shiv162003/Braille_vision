import numpy as np
import pytest

from braille_dots.decode import (Cell, Tile, decode, detect_auto_scale, detect_image, find_peaks,
                                 map_to_frame, merge_cells, plan_tiles, preprocess_tile)


def blank():
    return np.zeros((80, 80, 9), np.float32)


# ------------------------------------------------------------------ decode

def test_single_peak_position_bits_size_confidence():
    o = blank()
    o[10, 20, 0] = 0.9
    o[10, 20, 1:7] = [0.5, 0.49, 0.9, 0.0, 0.0, 1.0]
    o[10, 20, 7:9] = [0.5, 0.25]
    cells = decode(o)
    assert len(cells) == 1
    c = cells[0]
    assert c.cx == pytest.approx(82.0) and c.cy == pytest.approx(42.0)
    assert c.bits == 0b100101  # dots 1, 3, 6 (0.5 counts as raised)
    assert c.w == pytest.approx(32.0) and c.h == pytest.approx(16.0)
    assert c.confidence == pytest.approx(0.9)
    assert c.dot_probs == pytest.approx((0.5, 0.49, 0.9, 0.0, 0.0, 1.0))


def test_accepts_batched_output():
    o = blank()
    o[3, 4, 0] = 1
    assert len(decode(o[None])) == 1


def test_subpixel_weighted_mean():
    o = blank()
    o[10, 20, 0] = 1.0
    o[10, 21, 0] = 0.5   # right
    o[9, 20, 0] = 0.25   # up
    c = decode(o)[0]
    total = 1.75
    assert c.cx == pytest.approx((20 + 0.5 + 0.5 / total) * 4)
    assert c.cy == pytest.approx((10 + 0.5 - 0.25 / total) * 4)


def test_subpixel_clamped_at_border():
    o = blank()
    o[0, 0, 0] = 1.0
    o[0, 1, 0] = 1.0 / 3
    o[1, 0, 0] = 1.0 / 3
    c = decode(o)[0]
    w = 1 + 2 / 3
    assert c.cx == pytest.approx((0.5 + (1 / 3) / w) * 4)
    assert c.cy == pytest.approx((0.5 + (1 / 3) / w) * 4)


@pytest.mark.parametrize("second", [(10, 21), (11, 20), (11, 21), (11, 19)])
def test_plateau_keeps_first_in_row_major_order(second):
    o = blank()
    o[10, 20, 0] = 0.8
    o[second[0], second[1], 0] = 0.8
    peaks = find_peaks(o[..., 0], 0.35)
    assert peaks == [(10, 20)]


def test_plateau_diagonal_up_right_first():
    h = np.zeros((80, 80), np.float32)
    h[10, 21] = 0.8
    h[11, 20] = 0.8
    assert find_peaks(h, 0.35) == [(10, 21)]


def test_threshold_inclusive():
    o = blank()
    o[5, 5, 0] = 0.35
    o[30, 30, 0] = 0.3499
    cells = decode(o)
    assert len(cells) == 1 and cells[0].cx == pytest.approx(22.0)
    assert len(decode(o, center_threshold=0.3)) == 2
    o[5, 5, 1] = 0.7
    assert decode(o)[0].bits == 1
    assert decode(o, dot_threshold=0.8)[0].bits == 0


def test_strictly_lower_neighbour_is_not_peak_and_order_row_major():
    o = blank()
    o[10, 20, 0] = 0.9
    o[10, 21, 0] = 0.8
    o[50, 5, 0] = 0.6
    o[2, 70, 0] = 0.7
    cells = decode(o)
    got = np.array([(c.cy, c.cx) for c in cells])
    np.testing.assert_allclose(got, [(10.0, 282.0), (42.0, (20.5 + 0.8 / 1.7) * 4), (202.0, 22.0)], rtol=1e-6)


# ------------------------------------------------------------------ tiles

def test_plan_tiles_cover_and_shift_last_back():
    tiles = plan_tiles(1000, 700, 1.0)
    xs = sorted({t.x for t in tiles})
    ys = sorted({t.y for t in tiles})
    assert xs == pytest.approx([0, 272, 544, 680])
    assert ys == pytest.approx([0, 272, 380])
    assert len(tiles) == 12
    assert all(t.source_size == 320 and t.scale == 1.0 for t in tiles)
    assert tiles[0].x == 0 and tiles[0].y == 0 and tiles[1].x == 272 and tiles[1].y == 0  # row-major


def test_plan_tiles_scale_and_small_frame():
    tiles = plan_tiles(200, 150, 1.0)
    assert tiles == [Tile(0.0, 0.0, 320.0, 320)]
    tiles = plan_tiles(1280, 960, 0.5)  # source 640, step 544
    assert sorted({t.x for t in tiles}) == pytest.approx([0, 544, 640])
    assert sorted({t.y for t in tiles}) == pytest.approx([0, 320])
    assert tiles[0].scale == pytest.approx(0.5)
    tiles = plan_tiles(320, 320, 1.0)
    assert len(tiles) == 1


def test_plan_tiles_matches_kotlin_tests():
    """Same cases as android/core TilePlannerTest (full-frame paths)."""
    assert plan_tiles(200, 100, 1.0) == [Tile(0.0, 0.0, 320.0)]
    assert plan_tiles(320, 320, 1.0) == [Tile(0.0, 0.0, 320.0)]
    assert plan_tiles(640, 640, 0.5) == [Tile(0.0, 0.0, 640.0)]
    tiles = plan_tiles(1280, 960, 1.0)
    assert sorted({t.x for t in tiles}) == pytest.approx([0, 272, 544, 816, 960])
    assert sorted({t.y for t in tiles}) == pytest.approx([0, 272, 544, 640])
    assert len(tiles) == 20 and tiles[1] == Tile(272.0, 0.0, 320.0) and tiles[5] == Tile(0.0, 272.0, 320.0)
    tiles = plan_tiles(1280, 960, 2.0)
    assert all(t.source_size == 160 for t in tiles)
    assert max(t.x + t.source_size for t in tiles) == pytest.approx(1280)
    assert [t.x for t in plan_tiles(700, 300, 1.0)] == pytest.approx([0, 272, 380])
    assert [t.x for t in plan_tiles(640, 320, 1.0, overlap_fraction=0.0)] == pytest.approx([0, 320])


def test_tile_to_frame():
    t = Tile(100, 50, 640)
    assert t.scale == 0.5
    assert t.to_frame(10, 20) == pytest.approx((120, 90))


def test_preprocess_identity_is_exact():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 256, (320, 320)).astype(np.uint8)
    out = preprocess_tile(g, Tile(0, 0, 320))
    assert out.shape == (320, 320) and out.dtype == np.float32
    np.testing.assert_allclose(out, g / 255.0, atol=1e-6)


def test_preprocess_bilinear_and_clamp():
    g = np.tile(np.arange(100, dtype=np.float32), (60, 1)).astype(np.uint8)  # value = x
    t = Tile(10, 5, 160)  # scale 2: fx = 10 + (i + 0.5) / 2 - 0.5
    out = preprocess_tile(g, t) * 255
    i = np.arange(320)
    fx = np.clip(10 + (i + 0.5) / 2 - 0.5, 0, 99)
    np.testing.assert_allclose(out[0], fx, atol=1e-3)
    # left of the frame clamps to the edge pixel
    out = preprocess_tile(g, Tile(-20, 0, 320)) * 255
    assert np.all(out[:, :20] == 0)
    assert out[0, 21] == pytest.approx(1.0, abs=1e-4)
    # below the frame clamps to the last row
    g2 = np.tile(np.arange(60, dtype=np.uint8)[:, None], (1, 100))
    out = preprocess_tile(g2, Tile(0, 0, 320)) * 255
    assert np.all(out[59:] == pytest.approx(59))


def test_map_to_frame():
    c = Cell(160, 80, 30, 40, 5, 0.9, (0,) * 6)
    m = map_to_frame([c], Tile(100, 50, 640))[0]
    assert (m.cx, m.cy, m.w, m.h) == pytest.approx((420, 210, 60, 80))
    assert m.bits == 5 and m.confidence == 0.9


def test_merge_cells():
    a = Cell(100, 100, 20, 30, 1, 0.9, (0,) * 6)
    b = Cell(104, 100, 30, 30, 2, 0.95, (0,) * 6)   # 4 px away < 0.5 * 20 -> duplicate, higher conf
    c = Cell(111, 100, 20, 30, 3, 0.5, (0,) * 6)    # 11 px from a, 7 from b (< 10) -> dup of b
    d = Cell(200, 100, 20, 30, 4, 0.7, (0,) * 6)
    e = Cell(100, 110, 20, 30, 5, 0.6, (0,) * 6)    # exactly 10 from a, 10.8 from b -> kept (not < 10)
    out = merge_cells([a, b, c, d, e])
    assert [x.bits for x in out] == [2, 4, 5]


def test_detect_image_maps_and_merges():
    def fake(batch):
        o = np.zeros((len(batch), 80, 80, 9), np.float32)
        o[:, 40, 40, 0] = 1.0
        o[:, 40, 40, 7:9] = 0.5
        return o

    g = np.zeros((320, 640), np.uint8)
    cells = detect_image(g, fake, 1.0)  # tiles at x = 0, 272, 320
    assert sorted(c.cx for c in cells) == pytest.approx([162, 434, 482])
    assert all(c.cy == pytest.approx(162) for c in cells)
    cells = detect_image(g, fake, 2.0)  # source 160: x 0,136,272,408,480; y 0,136,160
    assert all(c.w == pytest.approx(16) for c in cells)
    xs = sorted({round(c.cx, 3) for c in cells})
    assert xs == pytest.approx([81, 217, 353, 489, 561])


def test_detect_auto_scale_rescales():
    def fake(batch):
        o = np.zeros((len(batch), 80, 80, 9), np.float32)
        for r in range(4):
            for q in range(4):
                o[:, 10 + 15 * r, 10 + 15 * q, 0] = 1.0
        o[..., 8] = 68 / 64  # 68 px tall at the tile scale
        o[..., 7] = 0.5
        return o

    g = np.zeros((320, 320), np.uint8)
    cells, scale = detect_auto_scale(g, fake)
    assert scale == pytest.approx(0.5)
    assert len(cells) > 0
