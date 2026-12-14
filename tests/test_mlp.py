"""Lancer :  python -m pytest -q"""
import numpy as np
import pandas as pd

from src.config import QUANTILES
from src.models.mlp_quantiles import MLPQuantiles


def _petit_reseau(rng):
    m = MLPQuantiles(hidden=(4, 3))
    dims = [3, 4, 3, 5]
    m.W_ = [rng.normal(0, 0.5, (dims[i], dims[i + 1])) for i in range(3)]
    m.b_ = [rng.normal(0, 0.1, d) for d in dims[1:]]
    return m


def test_gradient_coherent_avec_differences_finies():
    rng = np.random.default_rng(0)
    m = _petit_reseau(rng)
    A = rng.normal(size=(20, 3))
    y = rng.uniform(1, 10, 20)
    tau = np.asarray(QUANTILES)

    def perte():
        q, _ = m._forward(A)
        u = y[:, None] - q
        return float(np.mean(u * (tau - (u < 0))))

    q, cache = m._forward(A)
    dq = -(tau - (y[:, None] < q)) / (len(y) * len(tau))
    gW, gb = m._backward(dq, cache)
    eps = 1e-6
    for l, (i, j) in [(0, (1, 2)), (1, (0, 1)), (2, (2, 4))]:
        W = m.W_[l]
        W[i, j] += eps; lp = perte()
        W[i, j] -= 2 * eps; lm = perte()
        W[i, j] += eps
        assert abs((lp - lm) / (2 * eps) - gW[l][i, j]) < 1e-5
        b = m.b_[l]
        b[j] += eps; lp = perte()
        b[j] -= 2 * eps; lm = perte()
        b[j] += eps
        assert abs((lp - lm) / (2 * eps) - gb[l][j]) < 1e-5


def test_quantiles_non_croises_et_apprentissage():
    rng = np.random.default_rng(1)
    n = 800
    X = pd.DataFrame({"A": rng.uniform(20, 90, n), "U": rng.binomial(1, 0.4, n)})
    y = np.exp(0.8 + 0.01 * X.A + 0.3 * X.U + 0.3 * rng.normal(size=n))
    m = MLPQuantiles(epochs=15).fit(X, y)
    Q = m.predict_quantiles(X)
    assert Q.shape == (n, 5)
    assert (np.diff(Q, axis=1) >= 0).all()
    # la perte finale doit être meilleure que celle d'un réseau qui n'a pas appris
    assert m.perte_train_ < MLPQuantiles(epochs=0).fit(X, y).perte_train_
