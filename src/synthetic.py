"""Jeux synthétiques (partie d'Ikram) : durée de séjour log-normale, trois scénarios.

Même interface que la préparation réelle : `preparer_synthetique()` écrit
data/splits/<scenario>_{train,calib,test}.csv, graine SEED = 42.
Colonnes vrai_q05 ... vrai_q95 : vrais quantiles du modèle, pour mesurer l'écart des modèles.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import QCOLS, QUANTILES, SEED
from .io_utils import ecrire_splits


SCENARIOS = ("synth_constante", "synth_hetero", "synth_bornee")


def synthetique(scenario, n=20000, seed=SEED):
    """Modèle log-normal du planning (diapo 7). Renvoie aussi les vrais quantiles (vrai_q*)."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(20, 90, n)
    U = rng.binomial(1, 0.4, n)
    K = rng.poisson(2, n)
    mu = 0.8 + 0.006 * (A - 50) + 0.3 * U + 0.12 * K
    if scenario == "synth_constante":
        sigma = np.full(n, 0.35)       # choix à confirmer avec Ikram
    else:
        sigma = 0.2 + 0.004 * np.maximum(A - 50, 0) + 0.15 * U
    y = np.exp(mu + sigma * rng.standard_normal(n))
    vrais = np.exp(mu[:, None] + sigma[:, None] * norm.ppf(QUANTILES)[None, :])
    if scenario == "synth_bornee":
        # floor(x + 0.5) est croissante : on peut l'appliquer aux quantiles
        y = np.clip(np.floor(y + 0.5), 1, 14)
        vrais = np.clip(np.floor(vrais + 0.5), 1, 14)
    df = pd.DataFrame({"encounter_id": np.arange(n), "patient_nbr": np.arange(n),
                       "A": A, "U": U, "K": K, "y": y})
    df[["vrai_" + c for c in QCOLS]] = vrais
    return df


def preparer_synthetique():
    for sc in SCENARIOS:
        df = synthetique(sc)
        a, b = int(0.6 * len(df)), int(0.8 * len(df))
        ecrire_splits(sc, {"train": df.iloc[:a], "calib": df.iloc[a:b], "test": df.iloc[b:]})


