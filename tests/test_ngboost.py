"""Lancer :  python -m pytest -q"""
import numpy as np
import pandas as pd

from src.models.ngboost_model import NGBoostQuantiles


def test_ngboost_quantiles_forme_et_ordre():
    rng = np.random.default_rng(2)
    n = 400
    X = pd.DataFrame({"A": rng.uniform(20, 90, n), "U": rng.binomial(1, 0.4, n)})
    y = np.exp(0.8 + 0.01 * X.A + 0.3 * X.U + 0.3 * rng.normal(size=n))
    m = NGBoostQuantiles(n_estimators=30).fit(X, y)
    Q = m.predict_quantiles(X)
    assert Q.shape == (n, 5)
    assert (np.diff(Q, axis=1) >= 0).all()
    assert (Q > 0).all()


def test_ngboost_deux_lois():
    rng = np.random.default_rng(3)
    n = 400
    X = pd.DataFrame({"A": rng.uniform(20, 90, n), "U": rng.binomial(1, 0.4, n)})
    y = np.exp(0.8 + 0.01 * X.A + 0.3 * X.U + 0.3 * rng.normal(size=n))
    for loi in ("lognormal", "normal"):
        m = NGBoostQuantiles(dist=loi, n_estimators=30).fit(X, y)
        Q = m.predict_quantiles(X)
        assert Q.shape == (n, 5) and (np.diff(Q, axis=1) >= 0).all()
        assert np.isfinite(m.log_vraisemblance(X, y))
        assert 0 <= m.taux_quantiles_negatifs(X) <= 100
    # la log-normale respecte la positivité : jamais de quantile négatif
    assert NGBoostQuantiles("lognormal", n_estimators=30).fit(X, y).taux_quantiles_negatifs(X) == 0


def test_ngboost_loi_inconnue():
    import pytest
    with pytest.raises(AssertionError):
        NGBoostQuantiles(dist="gamma")
