"""Losses for the Braille dot model.

``y_true`` is the packed target (B, 80, 80, 10): heat, dots x6, size x2, mask
(see ``targets.pack_targets``). ``y_pred`` is the model output (B, 80, 80, 9) with
activations already applied, so the losses work on probabilities (clipped).
"""

from __future__ import annotations

import tensorflow as tf

EPS = 1e-4


def focal_heatmap_loss(heat_true, heat_pred, alpha: float = 2.0, beta: float = 4.0):
    """Penalty-reduced pixel-wise focal loss (CenterNet), normalised by the number of centres."""
    p = tf.clip_by_value(heat_pred, EPS, 1.0 - EPS)
    pos = tf.cast(heat_true >= 1.0 - 1e-6, tf.float32)
    neg = 1.0 - pos
    pos_loss = -tf.math.log(p) * tf.pow(1.0 - p, alpha) * pos
    neg_loss = -tf.math.log(1.0 - p) * tf.pow(p, alpha) * tf.pow(1.0 - heat_true, beta) * neg
    num_pos = tf.reduce_sum(pos)
    return (tf.reduce_sum(pos_loss) + tf.reduce_sum(neg_loss)) / tf.maximum(num_pos, 1.0)


def masked_bce(dots_true, dots_pred, mask):
    """Binary cross-entropy on the dot channels where mask == 1."""
    p = tf.clip_by_value(dots_pred, EPS, 1.0 - EPS)
    bce = -(dots_true * tf.math.log(p) + (1.0 - dots_true) * tf.math.log(1.0 - p))
    return tf.reduce_sum(bce * mask) / tf.maximum(tf.reduce_sum(mask) * 6.0, 1.0)


def masked_l1(size_true, size_pred, mask):
    """L1 on (w/64, h/64) where mask == 1."""
    return tf.reduce_sum(tf.abs(size_true - size_pred) * mask) / tf.maximum(tf.reduce_sum(mask) * 2.0, 1.0)


def split_targets(y_true):
    return y_true[..., 0:1], y_true[..., 1:7], y_true[..., 7:9], y_true[..., 9:10]


def total_loss(y_true, y_pred, w_heat: float = 1.0, w_dots: float = 1.0, w_size: float = 5.0):
    """Returns (total, dict of components)."""
    heat_t, dots_t, size_t, mask = split_targets(y_true)
    l_heat = focal_heatmap_loss(heat_t, y_pred[..., 0:1])
    l_dots = masked_bce(dots_t, y_pred[..., 1:7], mask)
    l_size = masked_l1(size_t, y_pred[..., 7:9], mask)
    total = w_heat * l_heat + w_dots * l_dots + w_size * l_size
    return total, {"heat": l_heat, "dots": l_dots, "size": l_size}
