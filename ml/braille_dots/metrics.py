"""Detection and reading metrics for Braille cells.

Predictions are anything with cx, cy, w, h, bits, confidence (``decode.Cell``) or rows
(cx, cy, w, h, bits, confidence). Ground truth is an (N, 5) array: cx, cy, w, h, bits.

Matching is one-to-one, greedy by descending prediction confidence: each prediction takes
the nearest still-unmatched ground-truth cell whose centre is closer than
``distance_factor`` * that ground-truth cell's width.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _pred_array(preds) -> np.ndarray:
    rows = [(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])) for p in preds]
    return np.asarray(rows, np.float64).reshape(-1, 6)


def match(preds, gt, distance_factor: float = 0.5) -> list[tuple[int, int]]:
    """Returns (pred_index, gt_index) pairs; pred indices refer to the given order."""
    p = _pred_array(preds)
    g = np.asarray(gt, np.float64).reshape(-1, 5)
    if len(p) == 0 or len(g) == 0:
        return []
    order = np.argsort(-p[:, 5], kind="stable")
    d = np.sqrt((p[:, None, 0] - g[None, :, 0]) ** 2 + (p[:, None, 1] - g[None, :, 1]) ** 2)
    limit = distance_factor * g[:, 2]
    taken = np.zeros(len(g), bool)
    pairs = []
    for pi in order:
        cand = np.where((d[pi] < limit) & ~taken)[0]
        if len(cand) == 0:
            continue
        gi = int(cand[np.argmin(d[pi, cand])])
        taken[gi] = True
        pairs.append((int(pi), gi))
    return pairs


@dataclass
class MetricAccumulator:
    """Sums counts over images; ``summary()`` gives the rates."""
    distance_factor: float = 0.5
    n_pred: int = 0
    n_gt: int = 0
    tp: int = 0
    tp_exact: int = 0
    dot_correct: np.ndarray = field(default_factory=lambda: np.zeros(6, np.int64))
    size_ratios_h: list = field(default_factory=list)
    size_ratios_w: list = field(default_factory=list)
    center_errors: list = field(default_factory=list)
    images: int = 0

    def add(self, preds, gt) -> dict:
        """Adds one image; returns that image's own counts."""
        p = _pred_array(preds)
        g = np.asarray(gt, np.float64).reshape(-1, 5)
        pairs = match(preds, g, self.distance_factor)
        exact = 0
        for pi, gi in pairs:
            pb, gb = int(p[pi, 4]), int(g[gi, 4])
            if pb == gb:
                exact += 1
            for k in range(6):
                if ((pb >> k) & 1) == ((gb >> k) & 1):
                    self.dot_correct[k] += 1
            if g[gi, 3] > 0:
                self.size_ratios_h.append(p[pi, 3] / g[gi, 3])
            if g[gi, 2] > 0:
                self.size_ratios_w.append(p[pi, 2] / g[gi, 2])
            self.center_errors.append(float(np.hypot(p[pi, 0] - g[gi, 0], p[pi, 1] - g[gi, 1]) / max(g[gi, 3], 1e-6)))
        self.n_pred += len(p)
        self.n_gt += len(g)
        self.tp += len(pairs)
        self.tp_exact += exact
        self.images += 1
        return {"pred": len(p), "gt": len(g), "tp": len(pairs), "tp_exact": exact}

    def summary(self) -> dict:
        def f1(prec, rec):
            return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        prec = self.tp / self.n_pred if self.n_pred else 0.0
        rec = self.tp / self.n_gt if self.n_gt else 0.0
        cprec = self.tp_exact / self.n_pred if self.n_pred else 0.0
        crec = self.tp_exact / self.n_gt if self.n_gt else 0.0
        per_dot = (self.dot_correct / self.tp).tolist() if self.tp else [0.0] * 6
        return {
            "images": self.images,
            "gt_cells": self.n_gt,
            "pred_cells": self.n_pred,
            "matched": self.tp,
            "precision": prec,
            "recall": rec,
            "f1": f1(prec, rec),
            "pattern_accuracy": self.tp_exact / self.tp if self.tp else 0.0,
            "per_dot_accuracy": per_dot,
            "char_precision": cprec,
            "char_recall": crec,
            "char_f1": f1(cprec, crec),
            "median_height_ratio": float(np.median(self.size_ratios_h)) if self.size_ratios_h else None,
            "median_width_ratio": float(np.median(self.size_ratios_w)) if self.size_ratios_w else None,
            "median_center_error_rel_h": float(np.median(self.center_errors)) if self.center_errors else None,
        }


def evaluate_pairs(pairs_of_preds_and_gt, distance_factor: float = 0.5) -> dict:
    """Convenience: metrics over an iterable of (preds, gt) per image."""
    acc = MetricAccumulator(distance_factor)
    for preds, gt in pairs_of_preds_and_gt:
        acc.add(preds, gt)
    return acc.summary()


def evaluate_synthetic(predict_fn, samples, center_threshold: float = 0.35, dot_threshold: float = 0.5,
                       batch_size: int = 16, distance_factor: float = 0.5) -> dict:
    """Metrics on synthetic samples fed whole (one 320 x 320 tile each, scale 1).

    ``samples`` have ``.image`` (uint8 (S, S)) and ``.cells`` ((N, 5) input pixels);
    ``predict_fn`` maps (n, S, S, 1) float32 in 0..1 to (n, 80, 80, 9).
    """
    from .decode import decode

    acc = MetricAccumulator(distance_factor)
    for b in range(0, len(samples), batch_size):
        chunk = samples[b:b + batch_size]
        x = np.stack([s.image for s in chunk]).astype(np.float32)[..., None] / 255.0
        outs = np.asarray(predict_fn(x))
        for s, o in zip(chunk, outs):
            acc.add(decode(o, center_threshold, dot_threshold), s.cells)
    return acc.summary()
