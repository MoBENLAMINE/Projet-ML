"""NGBoost avec loi log-normale (Duan et al., 2020).

La durée de séjour est positive et asymétrique : on modélise log-normal, ce qui
correspond au générateur des jeux synthétiques. Les quantiles viennent de la loi prédite.
Réglages fixes (pas de tuning sur calibration ni test).
"""
import numpy as np
from ngboost import NGBRegressor
from ngboost.distns import LogNormal

from ..config import QUANTILES, SEED
from .encodage import Encodeur


class NGBoostQuantiles:
    def __init__(self, n_estimators=300, learning_rate=0.05, seed=SEED):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y, float)
        assert (y > 0).all(), "NGBoost log-normal : la cible doit être strictement positive"
        self.enc_ = Encodeur().fit(X)
        self.ngb_ = NGBRegressor(Dist=LogNormal, n_estimators=self.n_estimators,
                                 learning_rate=self.learning_rate, verbose=False,
                                 random_state=self.seed).fit(self.enc_.transform(X), y)
        return self

    def predict_quantiles(self, X):
        """Matrice (n, 5) : quantiles 0,05 ; 0,10 ; 0,50 ; 0,90 ; 0,95, non croisés."""
        dist = self.ngb_.pred_dist(self.enc_.transform(X))
        Q = np.column_stack([dist.ppf(q) for q in QUANTILES])
        return np.sort(Q, axis=1)
