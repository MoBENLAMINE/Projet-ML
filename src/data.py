"""Préparation des données : jeu réel UCI (Diabetes 130-US, id 296) et jeux synthétiques.

Sorties : data/splits/<jeu>_{train,calib,test}.csv, contrat lu par src/io_utils.py.
- Découpage par patient (patient_nbr), graine SEED = 42, aucun patient dans deux parties.
- Calibration et test : un seul séjour par patient, tiré au hasard avec la graine.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import GroupShuffleSplit

from .config import FEATURES_A, QCOLS, QUANTILES, SEED
from .io_utils import RACINE

SCENARIOS = ("synth_constante", "synth_hetero", "synth_bornee")


def _ecrire(jeu, parties):
    d = RACINE / "data" / "splits"
    d.mkdir(parents=True, exist_ok=True)
    for nom, df in parties.items():
        df.to_csv(d / f"{jeu}_{nom}.csv", index=False)
        print(f"{jeu}_{nom}.csv : {len(df)} lignes")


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
        _ecrire(sc, {"train": df.iloc[:a], "calib": df.iloc[a:b], "test": df.iloc[b:]})


def preparer_reel(chemin=None):
    """Lit data/raw/diabetic_data.csv et écrit les splits du jeu 'reel'.

    Cible y = time_in_hospital (jours, 1 à 14). Les valeurs '?' sont des manquantes ;
    les catégories manquantes deviennent la modalité 'Inconnu'. L'âge est ramené à son
    indice de tranche de 10 ans (0 = [0-10) ... 9 = [90-100)).
    """
    chemin = chemin or RACINE / "data" / "raw" / "diabetic_data.csv"
    df = pd.read_csv(chemin, na_values="?", keep_default_na=False, low_memory=False)
    df["y"] = df["time_in_hospital"]
    tranches = {f"[{i}-{i + 10})": i // 10 for i in range(0, 100, 10)}
    df["age"] = df["age"].map(tranches)
    assert df["age"].notna().all(), "Tranche d'âge non reconnue"
    cats = ["race", "gender", "payer_code", "medical_specialty",
            "admission_type_id", "admission_source_id"]
    df[cats] = df[cats].astype(object).where(df[cats].notna(), "Inconnu").astype(str)
    df = df[["encounter_id", "patient_nbr", "y"] + FEATURES_A]

    # 60 % des patients en entraînement, puis le reste coupé en deux (calibration, test)
    g1 = GroupShuffleSplit(n_splits=1, train_size=0.6, random_state=SEED)
    i_train, i_reste = next(g1.split(df, groups=df.patient_nbr))
    reste = df.iloc[i_reste]
    g2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=SEED)
    i_cal, i_test = next(g2.split(reste, groups=reste.patient_nbr))

    def un_sejour(d):   # un séjour tiré au hasard par patient
        return d.sample(frac=1, random_state=SEED).drop_duplicates("patient_nbr").sort_index()

    _ecrire("reel", {"train": df.iloc[i_train],
                     "calib": un_sejour(reste.iloc[i_cal]),
                     "test": un_sejour(reste.iloc[i_test])})
