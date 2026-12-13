#!/usr/bin/env python3
"""Evaluates a Braille dot model (.keras or .tflite).

(a) held-out synthetic shard (each 320 x 320 sample fed whole);
(b) AngelinaDataset real photos (evaluation only), tiled exactly like the app, at
    - native:  scale 1.0
    - oracle:  scale = 34 / median ground-truth cell height
    - auto:    scale 1.0, then 34 / median detected height (clamped 0.3..2.0), re-run

Example:
    python scripts/evaluate.py --model /home/claude/ml_out/run1/best.keras \
        --out-dir /home/claude/ml_out/run1/eval
Writes metrics.json, metrics.md and a few visualisations (vis/*.jpg).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

TARGET_CELL_HEIGHT = 34.0


def make_predict_fn(model_path: str, threads: int = 4):
    """Returns predict(x: (n,320,320,1) float32) -> (n,80,80,9) for a .keras or .tflite file."""
    if model_path.endswith(".tflite"):
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=model_path, num_threads=threads)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]["index"]
        out = interp.get_output_details()[0]["index"]

        def predict(x):
            res = []
            for i in range(len(x)):
                interp.set_tensor(inp, np.ascontiguousarray(x[i:i + 1], np.float32))
                interp.invoke()
                res.append(interp.get_tensor(out)[0].copy())
            return np.stack(res)
        return predict

    import keras
    import tensorflow as tf
    model = keras.models.load_model(model_path)
    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

    def predict(x):
        return infer(tf.convert_to_tensor(np.asarray(x, np.float32))).numpy()
    return predict


def draw_cells(gray: np.ndarray, preds, gt, pairs) -> np.ndarray:
    """GT boxes in green; predictions in blue (pattern right), red (wrong pattern or unmatched)."""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for cx, cy, w, h, _ in np.asarray(gt).reshape(-1, 5):
        cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), (0, 200, 0), 1)
    matched = {pi: gi for pi, gi in pairs}
    g = np.asarray(gt).reshape(-1, 5)
    for pi, c in enumerate(preds):
        ok = pi in matched and int(g[matched[pi], 4]) == c.bits
        col = (255, 80, 0) if ok else (0, 0, 255)
        x0, y0 = c.cx - c.w / 2, c.cy - c.h / 2
        cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + c.w), int(y0 + c.h)), col, 1)
        r = max(1, int(min(c.w, c.h) / 10))
        for k in range(6):
            col_k, row_k = k // 3, k % 3
            px = int(x0 + c.w * (0.25 + 0.5 * col_k))
            py = int(y0 + c.h * (1 / 6 + row_k / 3))
            cv2.circle(img, (px, py), r, col, -1 if (c.bits >> k) & 1 else 1)
    return img


def evaluate_angelina(predict, samples, mode: str, vis_dir: str | None = None, vis_count: int = 0,
                      center_threshold=0.35, dot_threshold=0.5) -> dict:
    from braille_dots.decode import detect_auto_scale, detect_image
    from braille_dots.metrics import MetricAccumulator, match

    acc = MetricAccumulator()
    scales = []
    t0 = time.time()
    for n, s in enumerate(samples):
        kw = dict(center_threshold=center_threshold, dot_threshold=dot_threshold)
        if mode == "native":
            scale = 1.0
            preds = detect_image(s.image, predict, scale, **kw)
        elif mode == "oracle":
            med = float(np.median(s.cells[:, 3])) if len(s.cells) else TARGET_CELL_HEIGHT
            scale = float(np.clip(TARGET_CELL_HEIGHT / med, 0.3, 2.0))
            preds = detect_image(s.image, predict, scale, **kw)
        elif mode == "auto":
            preds, scale = detect_auto_scale(s.image, predict, TARGET_CELL_HEIGHT, **kw)
        else:
            raise ValueError(mode)
        scales.append(scale)
        acc.add(preds, s.cells)
        if vis_dir and n < vis_count:
            os.makedirs(vis_dir, exist_ok=True)
            img = draw_cells(s.image, preds, s.cells, match(preds, s.cells))
            name = os.path.splitext(os.path.basename(s.path))[0]
            cv2.imwrite(os.path.join(vis_dir, f"{mode}_{n:02d}_{name}.jpg"), img)
    m = acc.summary()
    m["mean_scale"] = float(np.mean(scales)) if scales else None
    m["seconds"] = time.time() - t0
    return m


def to_markdown(results: dict) -> str:
    cols = ["precision", "recall", "f1", "pattern_accuracy", "char_f1", "median_height_ratio"]
    lines = ["| set | mode | images | GT cells | " + " | ".join(cols) + " | mean scale |",
             "|---" * (len(cols) + 5) + "|"]
    for key, m in results.items():
        set_name, _, mode = key.partition(":")
        vals = []
        for c in cols:
            v = m.get(c)
            vals.append("-" if v is None else f"{v:.3f}")
        sc = m.get("mean_scale")
        lines.append(f"| {set_name} | {mode or '-'} | {m['images']} | {m['gt_cells']} | " + " | ".join(vals)
                     + f" | {'-' if sc is None else f'{sc:.2f}'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".keras or .tflite")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--synth-shard", default="/home/claude/ml_out/shards/val.npz")
    ap.add_argument("--synth-samples", type=int, default=300)
    ap.add_argument("--angelina-root", default="/home/claude/shiv162003/angelinadataset")
    ap.add_argument("--splits", default="books_val,handwritten_val,uploaded_test")
    ap.add_argument("--modes", default="native,oracle,auto")
    ap.add_argument("--limit", type=int, default=None, help="max images per split")
    ap.add_argument("--vis", type=int, default=3, help="visualisations per split and mode")
    ap.add_argument("--center-threshold", type=float, default=0.35)
    ap.add_argument("--dot-threshold", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)

    from braille_dots import angelina
    from braille_dots.metrics import evaluate_synthetic

    predict = make_predict_fn(args.model, args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    results = {}

    if args.synth_shard and os.path.exists(args.synth_shard):
        from braille_dots import synth
        samples = synth.load_shard(args.synth_shard)[: args.synth_samples]
        t0 = time.time()
        m = evaluate_synthetic(predict, samples, args.center_threshold, args.dot_threshold)
        m["seconds"] = time.time() - t0
        results["synthetic:-"] = m
        print(f"synthetic: F1 {m['f1']:.3f} pattern {m['pattern_accuracy']:.3f} charF1 {m['char_f1']:.3f}", flush=True)

    vis_dir = os.path.join(args.out_dir, "vis")
    for split in [s for s in args.splits.split(",") if s]:
        samples = angelina.load_split(split, args.angelina_root, args.limit)
        for mode in [m for m in args.modes.split(",") if m]:
            m = evaluate_angelina(predict, samples, mode, vis_dir, args.vis,
                                  args.center_threshold, args.dot_threshold)
            results[f"{split}:{mode}"] = m
            print(f"{split} {mode}: P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
                  f"pattern {m['pattern_accuracy']:.3f} charF1 {m['char_f1']:.3f} "
                  f"h-ratio {m['median_height_ratio']} scale {m['mean_scale']:.2f} ({m['seconds']:.0f}s)", flush=True)

    report = {"model": args.model, "center_threshold": args.center_threshold,
              "dot_threshold": args.dot_threshold, "results": results}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    md = f"# Evaluation of `{os.path.basename(args.model)}`\n\n" + to_markdown(results)
    with open(os.path.join(args.out_dir, "metrics.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
