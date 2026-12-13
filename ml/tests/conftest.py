"""Puts the ml folder on sys.path so `braille_dots` imports without installing."""
import os
import sys

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
