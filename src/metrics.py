"""Métriques : pinball, couverture, largeur, interval score (Winkler), MAE, couverture par groupe.

Toutes les fonctions prennent des tableaux (ou des Series) et renvoient un float,
sauf `couverture_par_groupe` qui renvoie un dictionnaire.
"""
import numpy as np


def pinball(y, q_pred, q):
    """Perte pinball moyenne pour le quantile q (q = 0,05 ; 0,10 ; 0,50 ; 0,90 ; 0,95)."""
    u = np.asarray(y, float) - np.asarray(q_pred, float)
    return float(np.mean(u * (q - (u < 0))))


def couverture(y, lo, hi):
    """Part des observations telles que lo <= y <= hi (bornes incluses)."""
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def largeur(lo, hi):
    """Largeur moyenne de l'intervalle, dans l'unité de y (jours)."""
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def interval_score(y, lo, hi, alpha):
    """Score d'intervalle de Winkler (Gneiting et Raftery, 2007).

    Pour un intervalle de couverture nominale 1 - alpha : largeur, plus une pénalité
    de 2/alpha fois la distance des observations manquées. Plus petit = meilleur.
    """
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((hi - lo)
                         + (2 / alpha) * (lo - y) * (y < lo)
                         + (2 / alpha) * (y - hi) * (y > hi)))


# Nom historique utilisé dans main.py et les tests
winkler = interval_score


def mae(y, pred):
    """Erreur absolue moyenne (par exemple entre la médiane prédite et y, ou entre
    une prédiction et les vrais quantiles en synthétique)."""
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float))))


def couverture_par_groupe(y, lo, hi, groupes):
    """Couverture et largeur dans chaque modalité d'une variable de groupe.

    groupes : tableau de même longueur que y (par exemple tranche d'âge ou type d'admission).
    Renvoie {modalité: {"n": effectif, "couverture": ..., "largeur": ...}}.
    """
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    groupes = np.asarray(groupes)
    out = {}
    for g in np.unique(groupes):
        k = groupes == g
        out[str(g)] = {"n": int(k.sum()),
                       "couverture": couverture(y[k], lo[k], hi[k]),
                       "largeur": largeur(lo[k], hi[k])}
    return out
