"""Encodage commun aux modèles d'Ikram : one-hot des catégories, colonnes numériques telles quelles."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from .lgbm_quantile import est_categorielle


class Encodeur:
    """Ajuste sur le train uniquement. Les modalités rares sont regroupées."""

    def fit(self, X):
        cats = [c for c in X.columns if est_categorielle(X[c], c)]
        self.ct_ = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                   min_frequency=min(100, max(2, len(X) // 200)),
                                   sparse_output=False), cats)],
            remainder="passthrough")
        self.ct_.fit(X)
        return self

    def transform(self, X):
        return np.asarray(self.ct_.transform(X), dtype=float)
