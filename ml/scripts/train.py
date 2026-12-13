#!/usr/bin/env python3
"""Trains the Braille dot model on synthetic shards (CPU friendly).

Examples:
    # make 20 shards of 1000 samples (4 processes) plus a validation shard, then train
    python scripts/train.py --shards-dir /home/claude/ml_out/shards --make-shards 20 \
        --steps 6000 --batch 16 --lr 2e-3 --out-dir /home/claude/ml_out/run1

Shards are ``train_0000.npz`` ... and ``val.npz`` made by ``braille_dots.synth.generate_shard``.
Training uses random 224 px crops (``--crop``) of the 320 px samples: the model is fully
convolutional and a crop step costs ~40% of a whole-sample step on CPU. Validation runs on
whole 320 px samples, and the saved models have the fixed [1, 320, 320, 1] input.
Writes ``best.keras`` (best validation character F1), ``last.keras`` and ``train_log.json``.
No flips: Braille is not mirror-symmetric, so a flip would corrupt the dot labels.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

VAL_SEED = 987_654_321
TRAIN_SEED_BASE = 1_000


def _make_one(args):
    path, n, seed, size = args
    from braille_dots import synth
    synth.generate_shard(path, n, seed, size)
    return path


def make_shards(shards_dir: str, count: int, shard_size: int, workers: int, val_size: int,
                size: int = 320) -> None:
    """Creates missing train shards (seeds TRAIN_SEED_BASE + k) and the validation shard."""
    import multiprocessing as mp
    os.makedirs(shards_dir, exist_ok=True)
    jobs = []
    for k in range(count):
        p = os.path.join(shards_dir, f"train_{k:04d}.npz")
        if not os.path.exists(p):
            jobs.append((p, shard_size, TRAIN_SEED_BASE + k, size))
    vp = os.path.join(shards_dir, "val.npz")
    if not os.path.exists(vp):
        jobs.append((vp, val_size, VAL_SEED, size))
    if not jobs:
        print("shards already present")
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(max(1, workers)) as pool:
        for p in pool.imap_unordered(_make_one, jobs):
            print(f"  wrote {os.path.basename(p)} ({time.time() - t0:.0f}s)", flush=True)


def shard_generator(paths: list[str], seed: int, sigma_divisor: float, crop: int = 0):
    """Endless generator of (image uint8 (C,C,1), packed targets (C/4,C/4,10)) over shards.

    With ``crop`` > 0 a random crop x crop window (offset a multiple of 4, so targets stay
    aligned with the output grid) is cut from each sample; the model is fully convolutional,
    and crops make a CPU training step ~2.5x cheaper than whole 320 px samples.
    """
    from braille_dots import synth
    from braille_dots.targets import make_targets, pack_targets

    rng = np.random.default_rng(seed)
    while True:
        for p in rng.permutation(paths):
            samples = synth.load_shard(str(p))
            for idx in rng.permutation(len(samples)):
                s = samples[idx]
                size = s.image.shape[0]
                t = pack_targets(make_targets(s.cells, input_size=size, sigma_divisor=sigma_divisor))
                img = s.image
                if 0 < crop < size:
                    oy, ox = (int(v) * 4 for v in rng.integers(0, (size - crop) // 4 + 1, 2))
                    img = img[oy:oy + crop, ox:ox + crop]
                    t = t[oy // 4:(oy + crop) // 4, ox // 4:(ox + crop) // 4]
                yield img[..., None], t


def build_dataset(paths, batch, seed, size, sigma_divisor, augment=True, crop=0):
    import tensorflow as tf

    if 0 < crop < size:
        size = crop
    out = size // 4
    ds = tf.data.Dataset.from_generator(
        lambda: shard_generator(paths, seed, sigma_divisor, crop),
        output_signature=(tf.TensorSpec((size, size, 1), tf.uint8),
                          tf.TensorSpec((out, out, 10), tf.float32)))
    ds = ds.shuffle(512, seed=seed)

    def aug(img, t):
        x = tf.cast(img, tf.float32) / 255.0
        if augment:
            mean = tf.reduce_mean(x)
            c = tf.random.uniform([], 0.75, 1.25)
            b = tf.random.uniform([], -0.08, 0.08)
            x = (x - mean) * c + mean + b
            sigma = tf.random.uniform([], 0.0, 0.025)
            x = x + tf.random.normal(tf.shape(x)) * sigma
            x = tf.clip_by_value(x, 0.0, 1.0)
        return x, t

    ds = ds.map(aug, num_parallel_calls=2).batch(batch, drop_remainder=True)
    return ds.prefetch(4)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", default="/home/claude/ml_out/shards")
    ap.add_argument("--make-shards", type=int, default=0, help="number of train shards to create if missing")
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--width", type=float, default=1.0, help="model width multiplier")
    ap.add_argument("--crop", type=int, default=224, help="train on random crops (multiple of 32); 0 = whole samples")
    ap.add_argument("--w-heat", type=float, default=1.0)
    ap.add_argument("--w-dots", type=float, default=1.0)
    ap.add_argument("--w-size", type=float, default=5.0)
    ap.add_argument("--sigma-divisor", type=float, default=6.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-samples", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="optional .keras model to continue from")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--out-dir", default="/home/claude/ml_out/run")
    args = ap.parse_args(argv)

    if args.make_shards:
        make_shards(args.shards_dir, args.make_shards, args.shard_size, args.workers, args.val_size)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import keras
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(args.seed)

    from braille_dots import synth
    from braille_dots.losses import total_loss
    from braille_dots.metrics import evaluate_synthetic
    from braille_dots.model import build_model, fixed_size_copy

    train_paths = sorted(glob.glob(os.path.join(args.shards_dir, "train_*.npz")))
    val_path = os.path.join(args.shards_dir, "val.npz")
    if not train_paths:
        sys.exit(f"no train_*.npz shards in {args.shards_dir} (use --make-shards N)")
    val_samples = synth.load_shard(val_path)[: args.eval_samples] if os.path.exists(val_path) else []
    size = synth.load_shard(train_paths[0])[0].image.shape[0]
    print(f"{len(train_paths)} train shards, {len(val_samples)} validation samples, image {size}px")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.crop and args.crop % 32:
        sys.exit("--crop must be a multiple of 32")
    model = build_model(args.width, None)
    if args.init:
        model.set_weights(keras.models.load_model(args.init).get_weights())
    params = model.count_params()
    print(f"model params: {params}")

    sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr * 0.05, decay_steps=max(1, args.steps - args.warmup),
        alpha=0.02, warmup_target=args.lr, warmup_steps=args.warmup)
    opt = keras.optimizers.AdamW(learning_rate=sched, weight_decay=args.weight_decay, clipnorm=5.0)

    ds = build_dataset(train_paths, args.batch, args.seed, size, args.sigma_divisor, not args.no_augment, args.crop)

    def save(path):
        fixed_size_copy(model, args.width, size).save(path)

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            pred = model(x, training=True)
            loss, parts = total_loss(y, pred, args.w_heat, args.w_dots, args.w_size)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss, parts

    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

    def predict(x):
        return infer(tf.convert_to_tensor(x)).numpy()

    log = {"args": vars(args), "params": int(params), "train": [], "eval": []}
    best = -1.0
    run = {"loss": 0.0, "heat": 0.0, "dots": 0.0, "size": 0.0, "n": 0}
    t_start = time.time()
    t_last = t_start
    steps_timed = 0
    step = 0
    for x, y in ds:
        step += 1
        loss, parts = train_step(x, y)
        run["loss"] += float(loss)
        for k in ("heat", "dots", "size"):
            run[k] += float(parts[k])
        run["n"] += 1
        steps_timed += 1
        if step % args.log_every == 0 or step == args.steps:
            now = time.time()
            n = run.pop("n")
            entry = {"step": step, **{k: v / n for k, v in run.items()},
                     "lr": float(sched(step)), "ms_per_step": (now - t_last) * 1000 / max(steps_timed, 1),
                     "elapsed_s": now - t_start}
            log["train"].append(entry)
            print(f"step {step:6d} loss {entry['loss']:.4f} heat {entry['heat']:.4f} dots {entry['dots']:.4f} "
                  f"size {entry['size']:.4f} lr {entry['lr']:.2e} {entry['ms_per_step']:.0f} ms/step", flush=True)
            run = {"loss": 0.0, "heat": 0.0, "dots": 0.0, "size": 0.0, "n": 0}
            t_last = time.time()
            steps_timed = 0
        if val_samples and (step % args.eval_every == 0 or step == args.steps):
            t0 = time.time()
            m = evaluate_synthetic(predict, val_samples)
            m.update(step=step, eval_s=time.time() - t0)
            log["eval"].append(m)
            print(f"  eval step {step}: P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
                  f"pattern {m['pattern_accuracy']:.3f} charF1 {m['char_f1']:.3f}", flush=True)
            score = m["char_f1"] + 1e-3 * m["f1"]
            if score > best:
                best = score
                save(os.path.join(args.out_dir, "best.keras"))
                log["best"] = m
            t_last = time.time()
            steps_timed = 0
            with open(os.path.join(args.out_dir, "train_log.json"), "w") as fh:
                json.dump(log, fh, indent=1)
        if step >= args.steps:
            break

    save(os.path.join(args.out_dir, "last.keras"))
    if not val_samples:
        save(os.path.join(args.out_dir, "best.keras"))
    log["total_s"] = time.time() - t_start
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as fh:
        json.dump(log, fh, indent=1)
    print(f"done in {log['total_s']:.0f}s; models in {args.out_dir}")


if __name__ == "__main__":
    main()
