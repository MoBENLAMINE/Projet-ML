"""Lancer :  python -m pytest -q"""
import numpy as np

from src import conformal as cf

from src import metrics as m


def test_exemple_a_la_main():
    y = [3, 5, 2, 9, 4]
    bas = [2, 3, 3, 4, 2]
    haut = [5, 6, 6, 7, 6]
    s = cf.scores_cqr(bas, haut, y)
    assert list(s) == [-1, -1, 1, 2, -2]
    # n = 5, alpha = 0.2 : k = ceil(6 * 0.8) = 5, donc Q = le plus grand score
    assert cf.quantile_conforme(s, 0.2) == 2
    lo, hi, Q = cf.cqr(bas, haut, y, [3], [8], 0.2, 1, 14)
    assert (lo[0], hi[0], Q) == (1, 10, 2)


def test_quantile_conforme_cas_limites():
    assert cf.quantile_conforme(np.arange(1, 100), 0.2) == 80
    assert cf.quantile_conforme([1, 2, 3], 0.1) == np.inf


def test_garantie_de_couverture():
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(300):
        y_cal, y_te = rng.normal(size=500), rng.normal(size=500)
        z = np.zeros(500)
        lo, hi, _ = cf.cqr(z - .3, z + .3, y_cal, z - .3, z + .3, 0.2)
        cov.append(m.couverture(y_te, lo, hi))
    assert 0.79 < np.mean(cov) < 0.81


def test_bornes_jamais_croisees():
    lo, hi, Q = cf.cqr([0, 0], [10, 10], [5, 5], [4], [6], 0.5)
    assert Q < 0 and lo[0] <= hi[0]


def test_metriques():
    assert m.pinball([10], [8], 0.9) == 1.8
    assert np.isclose(m.pinball([8], [10], 0.9), 0.2)
    assert m.couverture([1, 5], np.array([0, 0]), np.array([2, 2])) == 0.5
    assert m.winkler([5], [1], [3], 0.2) == 2 + 10 * 2
