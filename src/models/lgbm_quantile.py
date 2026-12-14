"""LightGBM quantile : un modèle par quantile."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import make_scorer, mean_pinball_loss
from sklearn.model_selection import GridSearchCV, GroupKFold

from ..config import QUANTILES, SEED

DEFAUT = dict(num_leaves=31, learning_rate=0.03, n_estimators=300, min_child_samples=50)
GRILLE = {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1], "n_estimators": [200, 500]}


def est_categorielle(serie, nom):
    return nom.endswith("_id") or not pd.api.types.is_numeric_dtype(serie)


class LGBMQuantile:
    def __init__(self, params=None):
        # params : {quantile: dict d'hyperparamètres}, issu du réglage
        self.params = params or {}

    def _preparer(self, X, apprendre=False):
        X = X.copy()
        if apprendre:
            self.categories_ = {c: sorted(X[c].fillna("Inconnu").astype(str).unique())
                                for c in X.columns if est_categorielle(X[c], c)}
        for c, cats in self.categories_.items():
            # une modalité inconnue à l'entraînement devient « manquante »
            X[c] = pd.Categorical(X[c].fillna("Inconnu").astype(str), categories=cats)
        return X

    @staticmethod
    def _estimateur(q, **kw):
        return LGBMRegressor(objective="quantile", alpha=q, random_state=SEED,
                             verbose=-1, n_jobs=-1, **kw)

    def regler(self, X_train, y_train, groupes, grille=None, n_splits=5):
        """GridSearchCV + GroupKFold, critère pinball, sur le TRAIN uniquement."""
        X = self._preparer(X_train, apprendre=True)
        base = {k: v for k, v in DEFAUT.items() if k not in (grille or GRILLE)}
        for q in QUANTILES:
            score = make_scorer(mean_pinball_loss, alpha=q, greater_is_better=False)
            gs = GridSearchCV(self._estimateur(q, **base), grille or GRILLE, scoring=score,
                              cv=GroupKFold(n_splits), refit=False, error_score="raise")
            gs.fit(X, y_train, groups=groupes)
            self.params[q] = gs.best_params_
            print(f"  q={q:.2f}  meilleurs : {gs.best_params_}  pinball={-gs.best_score_:.4f}")
        return self

    def fit(self, X_train, y_train):
        X = self._preparer(X_train, apprendre=True)
        self.modeles_ = {q: self._estimateur(q, **{**DEFAUT, **self.params.get(q, {})}).fit(X, y_train)
                         for q in QUANTILES}
        return self

    def predict_brut(self, X):
        Xp = self._preparer(X)
        return np.column_stack([self.modeles_[q].predict(Xp) for q in QUANTILES])

    def predict_quantiles(self, X):
        """(n, 5) dans l'ordre q05, q10, q50, q90, q95, sans croisement."""
        return np.sort(self.predict_brut(X), axis=1)

    def taux_croisement(self, X):
        """% de patients dont au moins deux quantiles sont dans le mauvais ordre AVANT tri."""
        return float(100 * np.mean((np.diff(self.predict_brut(X), axis=1) < 0).any(axis=1)))

    def contributions_largeur(self, X):
        """Valeurs SHAP de la largeur q90 - q10 (natif LightGBM : pred_contrib)."""
        Xp = self._preparer(X)
        haut = self.modeles_[0.90].booster_.predict(Xp, pred_contrib=True)
        bas = self.modeles_[0.10].booster_.predict(Xp, pred_contrib=True)
        return pd.DataFrame((haut - bas)[:, :-1], columns=Xp.columns)
