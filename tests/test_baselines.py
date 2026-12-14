"""Lancer :  python -m pytest -q"""
import numpy as np
import pandas as pd

from src.baselines import BaselineLineaire, BaselineMediane
from src.config import QUANTILES


def test_mediane_donne_les_quantiles_empiriques():
    y = np.arange(1, 101, dtype=float)
    Q = BaselineMediane().fit(pd.DataFrame({"A": y}), y).predict_quantiles(pd.DataFrame({"A": y[:3]}))
    assert Q.shape == (3, 5)
    assert np.allclose(Q[0], np.quantile(y, QUANTILES))


def test_lineaire_retrouve_une_pente():
    rng = np.random.default_rng(3)
    n = 2000
    A = rng.uniform(0, 10, n)
    y = 2 + 0.5 * A + rng.normal(0, 0.1, n)
    X = pd.DataFrame({"A": A})
    m = BaselineLineaire().fit(X, y)
    Q = m.predict_quantiles(X)
    assert Q.shape == (n, 5)
    assert (np.diff(Q, axis=1) >= 0).all()
    assert abs(np.median(Q[:, 2] - (2 + 0.5 * A))) < 0.1
