"""Prédiction conforme : split conformal, CQR (Romano et al., 2019), CQR Mondrian."""
import numpy as np


def quantile_conforme(scores, alpha):
    """k-ième plus petit score, avec k = ceil((n + 1)(1 - alpha))."""
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    k = int(np.ceil(round((n + 1) * (1 - alpha), 8)))   # round : évite 80.0000001 -> 81
    if k > n:
        return np.inf      # calibration trop petite pour garantir ce niveau
    return float(scores[k - 1])


def _finaliser(lo, hi, borne_min=None, borne_max=None):
    # Si Q < 0, les bornes peuvent se croiser : on les réordonne (la couverture ne baisse pas)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    if borne_min is not None or borne_max is not None:
        lo = np.clip(lo, borne_min, borne_max)
        hi = np.clip(hi, borne_min, borne_max)
    return lo, hi


def split_conformal(pred_cal, y_cal, pred_test, alpha, borne_min=None, borne_max=None):
    """Score |y - prédiction| ; même demi-largeur Q pour tous les patients."""
    Q = quantile_conforme(np.abs(np.asarray(y_cal) - np.asarray(pred_cal)), alpha)
    p = np.asarray(pred_test, float)
    lo, hi = _finaliser(p - Q, p + Q, borne_min, borne_max)
    return lo, hi, Q


def scores_cqr(lo_cal, hi_cal, y_cal):
    y = np.asarray(y_cal, float)
    return np.maximum(np.asarray(lo_cal) - y, y - np.asarray(hi_cal))


def cqr(lo_cal, hi_cal, y_cal, lo_test, hi_test, alpha, borne_min=None, borne_max=None):
    """Intervalle [q_bas(x) - Q ; q_haut(x) + Q]."""
    Q = quantile_conforme(scores_cqr(lo_cal, hi_cal, y_cal), alpha)
    lo, hi = _finaliser(np.asarray(lo_test, float) - Q, np.asarray(hi_test, float) + Q,
                        borne_min, borne_max)
    return lo, hi, Q


def cqr_mondrian(lo_cal, hi_cal, y_cal, g_cal, lo_test, hi_test, g_test, alpha,
                 n_min=100, borne_min=None, borne_max=None):
    """Un Q par groupe. Groupe de moins de n_min patients en calibration : Q global."""
    scores = scores_cqr(lo_cal, hi_cal, y_cal)
    g_cal, g_test = np.asarray(g_cal), np.asarray(g_test)
    Q_global = quantile_conforme(scores, alpha)
    Q_test = np.full(len(g_test), Q_global)
    Qs = {}
    for g in np.unique(g_test):
        masque = g_cal == g
        if masque.sum() >= n_min:
            Qs[g] = quantile_conforme(scores[masque], alpha)
            Q_test[g_test == g] = Qs[g]
    lo, hi = _finaliser(np.asarray(lo_test, float) - Q_test,
                        np.asarray(hi_test, float) + Q_test, borne_min, borne_max)
    return lo, hi, Qs
