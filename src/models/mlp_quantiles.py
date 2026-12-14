"""Réseau multi-quantiles en numpy pur (pas de PyTorch dans cet environnement).

Architecture : deux couches cachées ReLU, cinq sorties.
Les quantiles sont construits par cumul, donc non croisés par construction :
    q05 = z0,   q(k) = q(k-1) + softplus(z_k)
Perte : pinball moyenne sur les cinq quantiles. Optimiseur : Adam, mini-lots, graine SEED.
Réglages fixes (pas de tuning sur calibration ni test).
"""
import numpy as np

from ..config import QUANTILES, SEED
from .encodage import Encodeur


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class MLPQuantiles:
    def __init__(self, hidden=(64, 32), epochs=40, lr=1e-3, batch=256, seed=SEED):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch = batch
        self.seed = seed

    # ---------- passage avant / arrière ----------
    def _forward(self, A):
        acts = [A]
        h = A
        L = len(self.W_)
        for l in range(L - 1):
            h = np.maximum(h @ self.W_[l] + self.b_[l], 0.0)
            acts.append(h)
        z = h @ self.W_[-1] + self.b_[-1]
        v = np.concatenate([z[:, :1], _softplus(z[:, 1:])], axis=1)
        q = np.cumsum(v, axis=1)
        return q, (acts, z)

    def _backward(self, dq, cache):
        acts, z = cache
        L = len(self.W_)
        # dL/dv_k = somme des dL/dq_j pour j >= k (q = cumsum de v)
        dv = np.cumsum(dq[:, ::-1], axis=1)[:, ::-1]
        dz = np.empty_like(z)
        dz[:, 0] = dv[:, 0]
        dz[:, 1:] = dv[:, 1:] * _sigmoid(z[:, 1:])
        gW, gb = [None] * L, [None] * L
        g = dz
        for l in reversed(range(L)):
            gW[l] = acts[l].T @ g
            gb[l] = g.sum(axis=0)
            if l > 0:
                g = (g @ self.W_[l].T) * (acts[l] > 0)
        return gW, gb

    def _perte(self, A, y):
        q, _ = self._forward(A)
        tau = np.asarray(QUANTILES)
        u = y[:, None] - q
        return float(np.mean(u * (tau - (u < 0))))

    # ---------- entraînement ----------
    def fit(self, X, y):
        y = np.asarray(y, float)
        self.enc_ = Encodeur().fit(X)
        A = self.enc_.transform(X)
        self.mu_ = A.mean(axis=0)
        self.sd_ = A.std(axis=0) + 1e-8
        A = (A - self.mu_) / self.sd_

        rng = np.random.default_rng(self.seed)
        dims = [A.shape[1], *self.hidden, len(QUANTILES)]
        self.W_ = [rng.normal(0.0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i + 1]))
                   for i in range(len(dims) - 1)]
        self.b_ = [np.zeros(d) for d in dims[1:]]
        self.b_[-1][0] = 1.0            # le premier quantile démarre vers 1 jour
        tau = np.asarray(QUANTILES)

        params = self.W_ + self.b_
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        n = len(y)
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                q, cache = self._forward(A[idx])
                # dL/dq de la pinball moyenne (sur lot x 5 quantiles) : -(tau - 1{y < q}) / (n x 5)
                dq = -(tau - (y[idx][:, None] < q)) / (len(idx) * len(tau))
                gW, gb = self._backward(dq, cache)
                grads = gW + gb
                t += 1
                for j, (p, g) in enumerate(zip(params, grads)):
                    m[j] = b1 * m[j] + (1 - b1) * g
                    v[j] = b2 * v[j] + (1 - b2) * g * g
                    mh = m[j] / (1 - b1 ** t)
                    vh = v[j] / (1 - b2 ** t)
                    p -= self.lr * mh / (np.sqrt(vh) + eps)   # p modifié sur place
        self.perte_train_ = self._perte(A, y)
        return self

    def predict_quantiles(self, X):
        A = (self.enc_.transform(X) - self.mu_) / self.sd_
        q, _ = self._forward(A)
        return q
