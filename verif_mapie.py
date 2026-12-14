"""Contrôle : notre CQR doit donner les mêmes bornes que MAPIE (>= 1.0).
Usage : python verif_mapie.py
"""
import warnings

import numpy as np
from mapie.regression import ConformalizedQuantileRegressor

from src import conformal as cf
from src.io_utils import features, verifier_splits
from src.models.lgbm_quantile import LGBMQuantile

warnings.filterwarnings("ignore", message="X does not have valid feature names")
JEU = "synth_hetero"
s = verifier_splits(JEU)
X = {n: d[features(JEU)] for n, d in s.items()}
lgbm = LGBMQuantile().fit(X["train"], s["train"].y)
Xc, Xt = lgbm._preparer(X["calib"]), lgbm._preparer(X["test"])

bas, haut, med = (lgbm.modeles_[q] for q in (0.10, 0.90, 0.50))
ref = ConformalizedQuantileRegressor(estimator=[bas, haut, med],
                                     confidence_level=0.8, prefit=True)
ref.conformalize(Xc, s["calib"].y)
_, iv = ref.predict_interval(Xt, symmetric_correction=True)   # un seul Q, comme nous

lo, hi, Q = cf.cqr(bas.predict(Xc), haut.predict(Xc), s["calib"].y,
                   bas.predict(Xt), haut.predict(Xt), 0.2)
ecart = max(np.abs(iv[:, 0, 0] - lo).max(), np.abs(iv[:, 1, 0] - hi).max())
print(f"Q = {Q:.5f} ; écart maximal avec MAPIE = {ecart:.2e} jour")
assert ecart < 1e-6, "Différence avec MAPIE : à comprendre avant de rendre"
print("OK : même résultat que MAPIE.")
