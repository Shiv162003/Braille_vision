"""Loader for the AngelinaDataset evaluation splits (EVALUATION ONLY).

The dataset has no published licence: it is never used for training the shipped model
and never copied into the repository. Lists hold image paths relative to the list file's
folder, often with Windows backslashes. Each image X.jpg has X.csv with lines
``left;top;right;bottom;label`` (fractions 0..1 of width/height; label 1..63, bit k-1 =
dot k), front side only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_ROOT = "/home/claude/shiv162003/angelinadataset"
SPLITS = {
    "books_val": "books/val.txt",
    "handwritten_val": "handwritten/val.txt",
    "uploaded_test": "uploaded/test.txt",
}


@dataclass
class AngelinaSample:
    path: str
    image: np.ndarray   # uint8 (H, W) grayscale
    cells: np.ndarray   # float32 (N, 5): cx, cy, w, h, bits in pixels


def list_split(list_file: str) -> list[str]:
    """Absolute image paths listed in ``list_file`` (backslashes normalised)."""
    base = os.path.dirname(os.path.abspath(list_file))
    paths = []
    with open(list_file, encoding="utf-8") as fh:
        for line in fh:
            rel = line.strip().replace("\\", "/")
            if rel:
                paths.append(os.path.normpath(os.path.join(base, rel)))
    return paths


def read_cells(csv_path: str, width: int, height: int) -> np.ndarray:
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(";")
                if len(parts) < 5:
                    continue
                try:
                    l, t, r, b = (float(v) for v in parts[:4])
                    label = int(float(parts[4]))
                except ValueError:
                    continue
                if not 1 <= label <= 63:
                    continue
                l, r = l * width, r * width
                t, b = t * height, b * height
                rows.append(((l + r) / 2, (t + b) / 2, abs(r - l), abs(b - t), label))
    return np.asarray(rows, np.float32).reshape(-1, 5)


def load_image_and_cells(image_path: str) -> AngelinaSample:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape
    csv = os.path.splitext(image_path)[0] + ".csv"
    return AngelinaSample(image_path, img, read_cells(csv, w, h))


def load_split(name_or_list: str, root: str = DEFAULT_ROOT, limit: int | None = None) -> list[AngelinaSample]:
    """Loads a split by name (``books_val``, ``handwritten_val``, ``uploaded_test``) or list path."""
    list_file = os.path.join(root, SPLITS[name_or_list]) if name_or_list in SPLITS else name_or_list
    paths = list_split(list_file)
    if limit is not None:
        paths = paths[:limit]
    return [load_image_and_cells(p) for p in paths if os.path.exists(p)]
