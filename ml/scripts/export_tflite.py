#!/usr/bin/env python3
"""Exports a trained .keras dot model to TFLite and writes golden data for the Kotlin decoder.

Example:
    python scripts/export_tflite.py --model /home/claude/ml_out/run1/best.keras \
        --out /home/claude/ml_out/run1/braille_dots.tflite \
        --fp16-out /home/claude/ml_out/run1/braille_dots_fp16.tflite \
        --golden-raw /home/claude/ml_out/run1/golden_output.f32 \
        --golden-json /home/claude/ml_out/run1/golden_decode.json

The float32 model is the one to ship (input [1,320,320,1] float32, output [1,80,80,9]).
The golden raw file is one real float32 model output, little-endian, HWC row-major
(80*80*9 floats); the JSON holds the Python decode() result for it with default thresholds,
in input pixels (identity tile) and mapped through an example tile.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402


def convert(model, fp16: bool = False) -> bytes:
    import contextlib
    import io

    import tensorflow as tf

    # Batch fixed to 1 (the contract's [1, 320, 320, 1]): every shape is static, so no
    # SHAPE / STRIDED_SLICE / PACK ops are left around TRANSPOSE_CONV.
    import keras
    size = model.input_shape[1]
    fixed = keras.models.clone_model(model, input_tensors=keras.Input(batch_shape=(1, size, size, 1), name="image"))
    fixed.set_weights(model.get_weights())
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if fp16:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    with contextlib.redirect_stdout(io.StringIO()):   # Keras prints the whole SavedModel signature
        return conv.convert()


def tflite_ops(path_or_bytes) -> list[str]:
    import tensorflow as tf
    kw = {"model_content": path_or_bytes} if isinstance(path_or_bytes, (bytes, bytearray)) else {"model_path": path_or_bytes}
    interp = tf.lite.Interpreter(**kw)
    try:
        return sorted({op["op_name"] for op in interp._get_ops_details()})
    except Exception:  # private API may change
        return []


def run_tflite(content: bytes, x: np.ndarray, threads: int = 4) -> np.ndarray:
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=content, num_threads=threads)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    outs = []
    for k in range(len(x)):
        interp.set_tensor(i["index"], x[k:k + 1].astype(np.float32))
        interp.invoke()
        outs.append(interp.get_tensor(o["index"])[0].copy())
    return np.stack(outs)


def io_shapes(content: bytes):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=content)
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    return ([int(v) for v in i["shape"]], str(np.dtype(i["dtype"]))), ([int(v) for v in o["shape"]], str(np.dtype(o["dtype"])))


def sample_inputs(shard: str | None, n: int, seed: int = 7):
    """(images (n,320,320,1) float32, list of samples or None)."""
    from braille_dots import synth
    samples = None
    if shard and os.path.exists(shard):
        samples = synth.load_shard(shard)[:n]
    else:
        try:
            rng = np.random.default_rng(seed)
            samples = [synth.render_sample(rng) for _ in range(n)]
        except Exception:
            samples = None
    if samples:
        x = np.stack([s.image for s in samples]).astype(np.float32)[..., None] / 255.0
    else:
        x = np.random.default_rng(seed).random((n, 320, 320, 1), dtype=np.float32)
    return x, samples


def cells_json(cells):
    return [{"cx": c.cx, "cy": c.cy, "w": c.w, "h": c.h, "bits": c.bits,
             "confidence": c.confidence, "dot_probs": list(c.dot_probs)} for c in cells]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="float32 .tflite path")
    ap.add_argument("--fp16-out", default=None, help="optional float16-weights .tflite path")
    ap.add_argument("--verify-shard", default="/home/claude/ml_out/shards/val.npz")
    ap.add_argument("--verify-samples", type=int, default=4)
    ap.add_argument("--golden-raw", default=None)
    ap.add_argument("--golden-json", default=None)
    args = ap.parse_args(argv)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    from braille_dots.decode import CENTER_THRESHOLD, DOT_THRESHOLD, Tile, decode, map_to_frame

    model = keras.models.load_model(args.model)
    x, samples = sample_inputs(args.verify_shard, args.verify_samples)
    ref = np.asarray(model(x, training=False))

    report = {}
    variants = [("float32", args.out, False)] + ([("float16", args.fp16_out, True)] if args.fp16_out else [])
    content32 = None
    for name, path, fp16 in variants:
        content = convert(model, fp16)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(content)
        got = run_tflite(content, x)
        diff = float(np.max(np.abs(got - ref)))
        (ishape, idt), (oshape, odt) = io_shapes(content)
        n_cells_k = sum(len(decode(o)) for o in ref)
        n_cells_t = sum(len(decode(o)) for o in got)
        report[name] = {"path": path, "bytes": len(content), "max_abs_diff_vs_keras": diff,
                        "input": [ishape, idt], "output": [oshape, odt], "ops": tflite_ops(content),
                        "cells_keras": n_cells_k, "cells_tflite": n_cells_t}
        print(f"{name}: {path} {len(content) / 1024:.0f} KiB input {ishape} {idt} output {oshape} {odt} "
              f"max|tflite-keras| {diff:.2e} cells keras {n_cells_k} tflite {n_cells_t}")
        print(f"  ops: {', '.join(report[name]['ops'])}")
        if name == "float32":
            content32 = content
            out32 = got

    if args.golden_raw or args.golden_json:
        # the verification input with the most decoded cells
        k = int(np.argmax([len(decode(o)) for o in out32]))
        out = out32[k].astype("<f4")
        assert out.shape == (80, 80, 9)
        if args.golden_raw:
            os.makedirs(os.path.dirname(os.path.abspath(args.golden_raw)), exist_ok=True)
            out.tofile(args.golden_raw)
        cells = decode(out, CENTER_THRESHOLD, DOT_THRESHOLD)
        tile = Tile(100.0, 50.0, 400.0, 320)
        g = {
            "format": "float32 little-endian, shape [80, 80, 9], HWC row-major (index = (i*80 + j)*9 + c)",
            "center_threshold": CENTER_THRESHOLD, "dot_threshold": DOT_THRESHOLD,
            "identity_tile": {"x": 0.0, "y": 0.0, "sourceSize": 320.0, "inputSize": 320},
            "cells": cells_json(cells),
            "example_tile": {"x": tile.x, "y": tile.y, "sourceSize": tile.source_size, "inputSize": tile.input_size},
            "cells_example_tile": cells_json(map_to_frame(cells, tile)),
            "note": "cells are in decode order (row-major peak order), before any merge",
        }
        if samples is not None:
            g["ground_truth_cells_input_px"] = np.asarray(samples[k].cells).tolist()
        if args.golden_json:
            with open(args.golden_json, "w") as fh:
                json.dump(g, fh, indent=1)
        print(f"golden: {len(cells)} cells -> {args.golden_raw} / {args.golden_json}")
        report["golden_cells"] = len(cells)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'ops'} if isinstance(v, dict) else v
                      for k, v in report.items()}))
    return report


if __name__ == "__main__":
    main()
