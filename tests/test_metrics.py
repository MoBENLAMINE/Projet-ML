"""Lancer :  python -m pytest -q"""
import numpy as np

from src import metrics as m


def test_interval_score_egal_winkler():
    assert m.interval_score([5], [1], [3], 0.2) == m.winkler([5], [1], [3], 0.2) == 22


def test_mae():
    assert m.mae([1, 2, 3], [2, 2, 1]) == (1 + 0 + 2) / 3


def test_couverture_par_groupe():
    y = np.array([1, 5, 2, 9])
    lo = np.array([0, 0, 0, 0])
    hi = np.array([2, 2, 2, 2])
    g = np.array(["a", "a", "b", "b"])
    r = m.couverture_par_groupe(y, lo, hi, g)
    assert r["a"] == {"n": 2, "couverture": 0.5, "largeur": 2.0}
    assert r["b"] == {"n": 2, "couverture": 0.5, "largeur": 2.0}
