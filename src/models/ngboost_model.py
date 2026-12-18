"""NGBoost (Duan et al., 2020) avec deux lois possibles : log-normale ou normale.

La durée de séjour est positive et asymétrique : la log-normale respecte ces deux
propriétés (et correspond au générateur synthétique). La loi normale sert de comparaison :
elle est symétrique et peut prédire des quantiles négatifs.
Les quantiles viennent de la loi prédite (dist.ppf). Réglages fixes (pas de tuning sur
calibration ni test).
"""
import numpy as np
from ngboost import NGBRegressor
from ngboost.distns import LogNormal, Normal

from ..config import QUANTILES, SEED
from .encodage import Encodeur

LOIS = {"lognormal": LogNormal, "normal": Normal}


class NGBoostQuantiles:
    def __init__(self, dist="lognormal", n_estimators=300, learning_rate=0.05, seed=SEED):
        assert dist in LOIS, f"dist doit être parmi {list(LOIS)}"
        self.dist = dist
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y, float)
        if self.dist == "lognormal":
            assert (y > 0).all(), "NGBoost log-normal : la cible doit être strictement positive"
        self.enc_ = Encodeur().fit(X)
        self.ngb_ = NGBRegressor(Dist=LOIS[self.dist], n_estimators=self.n_estimators,
                                 learning_rate=self.learning_rate, verbose=False,
                                 random_state=self.seed).fit(self.enc_.transform(X), y)
        return self

    def predict_quantiles(self, X):
        """Matrice (n, 5) : quantiles 0,05 ; 0,10 ; 0,50 ; 0,90 ; 0,95, non croisés."""
        dist = self.ngb_.pred_dist(self.enc_.transform(X))
        Q = np.column_stack([dist.ppf(q) for q in QUANTILES])
        return np.sort(Q, axis=1)

    def log_vraisemblance(self, X, y):
        """Log-vraisemblance moyenne de y sous la loi prédite (plus grand = meilleur)."""
        dist = self.ngb_.pred_dist(self.enc_.transform(X))
        return float(np.mean(dist.logpdf(np.asarray(y, float))))

    def taux_quantiles_negatifs(self, X):
        """% de patients dont au moins un quantile prédit est négatif (impossible pour une durée)."""
        return float(100 * np.mean((self.predict_quantiles(X) < 0).any(axis=1)))
