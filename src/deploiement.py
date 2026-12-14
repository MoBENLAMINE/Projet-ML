"""Déploiement : modèle sauvegardé (médiane LightGBM + intervalles CQR) et fonction de prédiction.

L'artefact contient : le modèle entraîné sur le train, les constantes de calibration CQR
(calculées sur la calibration seulement), les bornes physiques, les modalités vues au train.
L'application (app.py) ne fait qu'appeler `predire`. Aucune donnée de test n'est utilisée.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import conformal as cf
from .config import NIVEAUX, QCOLS, bornes
from .io_utils import RACINE, features, verifier_splits
from .models.lgbm_quantile import LGBMQuantile

CHEMIN = RACINE / "models" / "modele_app.joblib"
LIBELLES_AGE = [f"[{10 * i}-{10 * i + 10})" for i in range(10)]


def calibrer(modele, cal, y_cal, bornes):
    """Constantes CQR par niveau, sur la calibration seulement."""
    pc = modele.predict_quantiles(cal)
    Q = {}
    for niveau, (alpha, bas, haut) in NIVEAUX.items():
        ib, ih = QCOLS.index(bas), QCOLS.index(haut)
        Q[niveau] = cf.quantile_conforme(cf.scores_cqr(pc[:, ib], pc[:, ih], np.asarray(y_cal, float)), alpha)
    return Q


def construire_artefact(jeu="reel"):
    s = verifier_splits(jeu)
    feats = features(jeu)
    tr, cal = s["train"], s["calib"]
    modele = LGBMQuantile().fit(tr[feats], tr.y)
    bmin, bmax = bornes(jeu)
    art = dict(modele=modele, Q=calibrer(modele, cal[feats], cal.y, (bmin, bmax)),
               bornes=(bmin, bmax), features=feats, categories=modele.categories_, jeu=jeu)
    CHEMIN.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, CHEMIN)
    return art


def charger(chemin=CHEMIN):
    chemin = Path(chemin)
    return joblib.load(chemin) if chemin.exists() else None


def predire(art, patient):
    """patient : dict avec une valeur pour chaque variable de art['features'].

    Renvoie la médiane et les intervalles 80 % et 90 %, en jours, ordonnés et dans les bornes.
    """
    X = pd.DataFrame([patient])[art["features"]]
    q = art["modele"].predict_quantiles(X)[0]
    bmin, bmax = art["bornes"]
    sortie = {"mediane": float(q[QCOLS.index("q50")])}
    for niveau, (alpha, bas, haut) in NIVEAUX.items():
        Q = art["Q"][niveau]
        lo, hi = cf._finaliser(np.array([q[QCOLS.index(bas)] - Q]),
                               np.array([q[QCOLS.index(haut)] + Q]), bmin, bmax)
        sortie[f"lo{niveau}"], sortie[f"hi{niveau}"] = float(lo[0]), float(hi[0])
    return sortie
