"""Réseau multi-quantiles en numpy pur (pas de PyTorch dans cet environnement).

Architecture : deux couches cachées ReLU, cinq sorties.
Les quantiles sont construits par cumul, donc non croisés par construction :
    q05 = z0,   q(k) = q(k-1) + softplus(z_k)
Perte : pinball moyenne sur les cinq quantiles. Optimiseur : Adam, mini-lots, graine SEED.

Early stopping : une partie du TRAIN (val_frac, par patient si `groupes` est donné) sert de
validation. L'entraînement s'arrête quand la perte de validation ne s'améliore plus pendant
`patience` epochs, et on restaure les meilleurs poids. `epochs` est le nombre MAXIMUM d'epochs.
Calibration et test ne servent jamais à l'entraînement ni à l'arrêt.
"""
import numpy as np

from ..config import QUANTILES, SEED
from .encodage import Encodeur


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class MLPQuantiles:
    def __init__(self, hidden=(64, 32), epochs=100, lr=1e-3, batch=256, seed=SEED,
                 val_frac=0.1, patience=5):
        self.hidden = hidden
        self.epochs = epochs              # maximum ; l'early stopping arrête avant
        self.val_frac = val_frac          # 0 = pas de validation, donc pas d'early stopping
        self.patience = patience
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

    def _separer_validation(self, n, groupes, rng):
        """Indices (apprentissage, validation) tirés dans le train. Par patient si groupes donné."""
        if self.val_frac <= 0:
            return np.arange(n), np.array([], dtype=int)
        if groupes is None:
            perm = rng.permutation(n)
            k = int(round(self.val_frac * n))
            return np.sort(perm[k:]), np.sort(perm[:k])
        g = np.asarray(groupes)
        uniques = rng.permutation(np.unique(g))
        k = max(1, int(round(self.val_frac * len(uniques))))
        masque = np.isin(g, uniques[:k])
        return np.where(~masque)[0], np.where(masque)[0]

    # ---------- entraînement ----------
    def fit(self, X, y, groupes=None):
        """groupes : identifiant patient (patient_nbr) pour une validation sans fuite entre séjours."""
        y = np.asarray(y, float)
        self.enc_ = Encodeur().fit(X)
        A = self.enc_.transform(X)
        self.mu_ = A.mean(axis=0)
        self.sd_ = A.std(axis=0) + 1e-8
        A = (A - self.mu_) / self.sd_

        rng = np.random.default_rng(self.seed)
        i_app, i_val = self._separer_validation(len(y), groupes, rng)
        A_val, y_val = A[i_val], y[i_val]
        A, y = A[i_app], y[i_app]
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
        self.historique_ = []                      # (perte apprentissage, perte validation) par epoch
        meilleur, sans_progres, copie = np.inf, 0, None
        self.epoque_retenue_ = 0
        for ep in range(self.epochs):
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
            if len(y_val):
                pv = self._perte(A_val, y_val)
                self.historique_.append((self._perte(A, y), pv))
                if pv < meilleur - 1e-6:
                    meilleur, sans_progres = pv, 0
                    copie = [p.copy() for p in params]
                    self.epoque_retenue_ = ep + 1
                else:
                    sans_progres += 1
                    if sans_progres >= self.patience:
                        break
        if copie is not None:                      # restaurer les meilleurs poids
            for p, c in zip(params, copie):
                p[...] = c
        self.perte_train_ = self._perte(A, y)
        self.perte_val_ = self._perte(A_val, y_val) if len(y_val) else None
        return self

    def predict_quantiles(self, X):
        A = (self.enc_.transform(X) - self.mu_) / self.sd_
        q, _ = self._forward(A)
        return q
