"""Quantile Regression Forests (Meinshausen, 2006)."""
import numpy as np
from quantile_forest import RandomForestQuantileRegressor
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

from ..config import QUANTILES, SEED
from .lgbm_quantile import est_categorielle

from ..metrics import pinball


class QRF:
    def __init__(self, n_estimators=300, min_samples_leaf=50, max_features=0.5):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features

    def fit(self, X_train, y_train):
        cats = [c for c in X_train.columns if est_categorielle(X_train[c], c)]
        # one-hot : les *_id restent des catégories ; les modalités rares sont regroupées
        self.encodeur_ = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                   min_frequency=min(100, max(2, len(X_train) // 200)),
                                   sparse_output=False), cats)],
            remainder="passthrough")
        Z = self.encodeur_.fit_transform(X_train).astype(np.float32)
        self.foret_ = RandomForestQuantileRegressor(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_samples_leaf=None,   # garder TOUTES les observations des feuilles (Meinshausen)
            random_state=SEED, n_jobs=-1)
        self.foret_.fit(Z, np.asarray(y_train, float))
        return self

    def predict_quantiles(self, X):
        Z = self.encodeur_.transform(X).astype(np.float32)
        lots = [self.foret_.predict(Z[i:i + 2000], quantiles=QUANTILES)
                for i in range(0, len(Z), 2000)]        # par lots : mémoire limitée
        return np.sort(np.vstack(lots).reshape(len(Z), len(QUANTILES)), axis=1)


def regler_qrf(X, y, groupes, feuilles=(20, 50, 100), n_splits=3):
    """Choisit min_samples_leaf par CV groupée (somme des 5 pinball), sur le TRAIN."""
    scores = {}
    for m in feuilles:
        s = []
        for i_app, i_val in GroupKFold(n_splits).split(X, y, groupes):
            f = QRF(n_estimators=100, min_samples_leaf=m).fit(X.iloc[i_app], y.iloc[i_app])
            P = f.predict_quantiles(X.iloc[i_val])
            s.append(sum(pinball(y.iloc[i_val], P[:, j], q) for j, q in enumerate(QUANTILES)))
        scores[m] = float(np.mean(s))
        print(f"  min_samples_leaf={m} : somme pinball={scores[m]:.4f}")
    return min(scores, key=scores.get)
