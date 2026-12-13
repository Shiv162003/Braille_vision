import numpy as np
import pytest

from braille_dots.decode import Cell
from braille_dots.metrics import MetricAccumulator, evaluate_pairs, match


def C(x, y, bits, conf=0.9, w=20.0, h=30.0):
    return Cell(x, y, w, h, bits, conf, (0.0,) * 6)


GT = np.array([[50, 50, 20, 30, 1], [100, 50, 20, 30, 3], [150, 50, 20, 30, 63]], np.float32)


def test_perfect():
    m = evaluate_pairs([([C(50, 50, 1), C(100, 50, 3), C(150, 50, 63)], GT)])
    assert m["precision"] == m["recall"] == m["f1"] == 1
    assert m["pattern_accuracy"] == 1 and m["char_f1"] == 1
    assert m["per_dot_accuracy"] == [1.0] * 6


def test_distance_rule_uses_half_gt_width():
    assert match([C(59.9, 50, 1)], GT[:1]) == [(0, 0)]
    assert match([C(60.1, 50, 1)], GT[:1]) == []


def test_one_to_one_greedy_by_confidence():
    preds = [C(52, 50, 1, conf=0.5), C(50, 50, 1, conf=0.9)]
    pairs = match(preds, GT[:1])
    assert pairs == [(1, 0)]
    m = evaluate_pairs([(preds, GT[:1])])
    assert m["precision"] == 0.5 and m["recall"] == 1


def test_pattern_and_char_f1():
    preds = [C(50, 50, 1), C(100, 50, 1), C(300, 300, 5)]  # 2nd wrong pattern (3 vs 1), 3rd false positive
    m = evaluate_pairs([(preds, GT)])
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["pattern_accuracy"] == pytest.approx(0.5)
    assert m["char_precision"] == pytest.approx(1 / 3)
    assert m["char_recall"] == pytest.approx(1 / 3)
    # dot 2 wrong on the second match, all others right
    assert m["per_dot_accuracy"] == pytest.approx([1, 0.5, 1, 1, 1, 1])


def test_accumulates_and_empty():
    acc = MetricAccumulator()
    acc.add([], GT)
    acc.add([C(50, 50, 1)], np.zeros((0, 5)))
    m = acc.summary()
    assert m["gt_cells"] == 3 and m["pred_cells"] == 1 and m["matched"] == 0
    assert m["f1"] == 0 and m["char_f1"] == 0
