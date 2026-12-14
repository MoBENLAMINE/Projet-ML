"""Interprétabilité (consigne du cours) : valeurs SHAP et importance par permutation.

- SHAP : valeurs de Shapley exactes pour les arbres, calculées par LightGBM (pred_contrib),
  sur le modèle de la médiane (q50), jeu de test.
- Importance par permutation : on mélange une variable, on mesure la hausse de l'erreur absolue
  de la médiane sur la CALIBRATION. Sert à interpréter, pas à régler : aucun choix n'en découle.
Sorties : results/interpretation/*.csv et figures/*.png.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from .io_utils import RACINE, features, verifier_splits
from .models.lgbm_quantile import LGBMQuantile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def interpreter(jeu="reel", repetitions=5, seed=42):
    s = verifier_splits(jeu)
    feats = features(jeu)
    tr, cal, te = s["train"], s["calib"], s["test"]
    modele = LGBMQuantile().fit(tr[feats], tr.y)   # mêmes réglages que le tableau de résultats
    i_med = 2                                       # position de q50 dans QUANTILES

    # ----- SHAP (TreeSHAP natif de LightGBM) sur le test -----
    Xte = modele._preparer(te[feats])
    contrib = modele.modeles_[0.5].booster_.predict(Xte, pred_contrib=True)[:, :-1]
    shap_moy = pd.Series(np.abs(contrib).mean(axis=0), index=feats).sort_values(ascending=False)

    # ----- Importance par permutation sur la calibration -----
    rng = np.random.default_rng(seed)
    base = float(np.mean(np.abs(cal.y.values - modele.predict_brut(cal[feats])[:, i_med])))
    perm = {}
    for f in feats:
        hausses = []
        for _ in range(repetitions):
            X = cal[feats].copy()
            X[f] = rng.permutation(X[f].values)
            mae = np.mean(np.abs(cal.y.values - modele.predict_brut(X)[:, i_med]))
            hausses.append(mae - base)
        perm[f] = np.mean(hausses)
    perm = pd.Series(perm).sort_values(ascending=False)

    out = RACINE / "results" / "interpretation"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = RACINE / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    shap_moy.rename("shap_moyen_jours").to_csv(out / f"{jeu}_shap_mediane.csv")
    perm.rename("hausse_mae_jours").to_csv(out / f"{jeu}_permutation_mediane.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    shap_moy[::-1].plot.barh(ax=axes[0], color="#4C72B0")
    axes[0].set_title("SHAP : impact moyen sur la médiane (jours)")
    perm[::-1].plot.barh(ax=axes[1], color="#DD8452")
    axes[1].set_title("Permutation : hausse de l'erreur absolue (jours)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{jeu}_interpretation.png", dpi=130)
    plt.close(fig)

    print("SHAP (impact moyen sur la médiane, jours) :")
    print(shap_moy.round(3).to_string())
    print("\nPermutation (hausse de l'erreur absolue, jours, calibration) :")
    print(perm.round(3).to_string())
    return shap_moy, perm
