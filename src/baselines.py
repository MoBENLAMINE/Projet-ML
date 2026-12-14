"""Baselines simples (étape 1 du projet) : à comparer aux modèles avancés.

- BaselineMediane : quantiles empiriques globaux de la cible sur le train. Même intervalle
  pour tous les patients. Aucune variable utilisée.
- BaselineLineaire : régression quantile linéaire, une par quantile (statsmodels QuantReg,
  méthode IRLS), sur les variables encodées et standardisées avec le train seulement.
Sorties au même format que les autres modèles (n, 5), quantiles non croisés (tri).
"""
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

from .config import QUANTILES
from .models.encodage import Encodeur


class BaselineMediane:
    def fit(self, X, y):
        self.q_ = np.quantile(np.asarray(y, float), QUANTILES)
        return self

    def predict_quantiles(self, X):
        return np.tile(self.q_, (len(X), 1))


class BaselineLineaire:
    def fit(self, X, y):
        y = np.asarray(y, float)
        self.enc_ = Encodeur().fit(X)
        A = self.enc_.transform(X)
        self.mu_ = A.mean(axis=0)
        self.sd_ = A.std(axis=0) + 1e-8
        A = sm.add_constant((A - self.mu_) / self.sd_, has_constant="add")
        self.beta_ = np.column_stack([QuantReg(y, A).fit(q=q, max_iter=2000).params
                                      for q in QUANTILES])
        return self

    def predict_quantiles(self, X):
        A = sm.add_constant((self.enc_.transform(X) - self.mu_) / self.sd_, has_constant="add")
        return np.sort(A @ self.beta_, axis=1)
