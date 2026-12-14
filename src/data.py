"""Préparation des données : jeu réel UCI (Diabetes 130-US, id 296).

Sorties : data/splits/<jeu>_{train,calib,test}.csv, contrat lu par src/io_utils.py.
- Découpage par patient (patient_nbr), graine SEED = 42, aucun patient dans deux parties.
- Calibration et test : un seul séjour par patient, tiré au hasard avec la graine.
Les jeux synthétiques sont dans src/synthetic.py.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import FEATURES_A, SEED
from .io_utils import RACINE, ecrire_splits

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

    ecrire_splits("reel", {"train": df.iloc[i_train],
                     "calib": un_sejour(reste.iloc[i_cal]),
                     "test": un_sejour(reste.iloc[i_test])})
