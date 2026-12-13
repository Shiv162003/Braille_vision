import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from braille_dots.losses import focal_heatmap_loss, masked_bce, masked_l1, total_loss  # noqa: E402
from braille_dots.model import build_model  # noqa: E402
from braille_dots.targets import make_targets, pack_targets  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return build_model()


def test_output_shape_and_ranges(model):
    assert model.input_shape == (None, 320, 320, 1)
    assert model.output_shape == (None, 80, 80, 9)
    x = np.random.default_rng(0).random((2, 320, 320, 1), dtype=np.float32)
    y = np.asarray(model(x, training=False))
    assert y.shape == (2, 80, 80, 9)
    assert np.all(y[..., :7] >= 0) and np.all(y[..., :7] <= 1)
    assert np.all(y[..., 7:] >= 0)


def test_param_count(model):
    n = model.count_params()
    assert 150_000 <= n <= 400_000, n


def test_converts_to_tflite_builtins_only(model):
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from export_tflite import convert, run_tflite, tflite_ops

    content = convert(model)   # builtins only: conversion fails on anything else
    interp = tf.lite.Interpreter(model_content=content)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    assert list(i["shape"]) == [1, 320, 320, 1] and i["dtype"] == np.float32
    assert list(o["shape"]) == [1, 80, 80, 9] and o["dtype"] == np.float32
    x = np.random.default_rng(1).random((1, 320, 320, 1), dtype=np.float32)
    np.testing.assert_allclose(run_tflite(content, x), np.asarray(model(x, training=False)), atol=1e-4)
    ops = set(tflite_ops(content))
    allowed = {"ADD", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D", "LOGISTIC", "MUL", "TRANSPOSE_CONV"}
    assert ops and ops <= allowed, ops - allowed


def _stub_sample(rng):
    """Tiny stand-in for synth.render_sample: white page, dark dots in a cell grid."""
    img = np.full((320, 320), 220, np.uint8)
    cells = []
    for r in range(4):
        for c in range(6):
            cx, cy, bits = 40 + c * 45, 45 + r * 70, int(rng.integers(1, 64))
            for k in range(6):
                if (bits >> k) & 1:
                    dx = -5 if k < 3 else 5
                    dy = (k % 3 - 1) * 10
                    img[cy + dy - 2:cy + dy + 3, cx + dx - 2:cx + dx + 3] = 40
            cells.append([cx, cy, 20, 30, bits])
    return img, np.array(cells, np.float32)


def test_losses_and_a_few_training_steps_reduce_loss():
    import keras
    rng = np.random.default_rng(0)
    data = [_stub_sample(rng) for _ in range(4)]
    x = np.stack([d[0] for d in data]).astype(np.float32)[..., None] / 255
    y = np.stack([pack_targets(make_targets(d[1])) for d in data])
    m = build_model(width=0.5)
    opt = keras.optimizers.AdamW(3e-3)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            loss, _ = total_loss(y, m(x, training=True))
        g = tape.gradient(loss, m.trainable_variables)
        opt.apply_gradients(zip(g, m.trainable_variables))
        return loss

    first = float(step(x, y))
    for _ in range(15):
        last = float(step(x, y))
    assert np.isfinite(first) and last < first


def test_loss_components_behave():
    y = pack_targets(make_targets(np.array([[100, 100, 20, 30, 7]], np.float32)))[None]
    heat, dots, size, mask = y[..., :1], y[..., 1:7], y[..., 7:9], y[..., 9:]
    perfect = float(focal_heatmap_loss(heat, np.clip(heat, 1e-4, 1 - 1e-4)))
    bad = float(focal_heatmap_loss(heat, np.full_like(heat, 0.5)))
    assert perfect < 0.1 < bad
    assert float(masked_bce(dots, dots, mask)) < 1e-3
    assert float(masked_bce(dots, 1 - dots, mask)) > 5
    assert float(masked_l1(size, size + 0.1, mask)) == pytest.approx(0.1, abs=1e-6)
