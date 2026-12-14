"""Lecture des splits et écriture des prédictions (contrat commun de l'équipe)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES_A, FEATURES_SYNTH, INTERDITES, QCOLS, SEED

RACINE = Path(__file__).resolve().parents[1]


def features(jeu):
    cols = FEATURES_A if jeu.startswith("reel") else FEATURES_SYNTH
    fuite = set(cols) & set(INTERDITES)
    assert not fuite, f"Fuite d'information : {fuite}"
    return cols


def charger_split(jeu, nom):
    """SEUL endroit à adapter si Mohammed nomme ou formate ses fichiers autrement."""
    base = jeu.removesuffix("_jitter")
    chemin = RACINE / "data" / "splits" / f"{base}_{nom}.csv"
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} absent : lance d'abord 'python main.py preparer'.")
    df = pd.read_csv(chemin)
    manquantes = [c for c in features(jeu) + ["encounter_id", "patient_nbr", "y"]
                  if c not in df.columns]
    assert not manquantes, f"Colonnes manquantes dans {chemin.name} : {manquantes}"
    if jeu.endswith("_jitter"):   # contrôle des ex æquo : y entier + bruit U(-0,5 ; 0,5)
        graine = SEED + {"train": 0, "calib": 1, "test": 2}[nom]
        df["y"] = df.y + np.random.default_rng(graine).uniform(-0.5, 0.5, len(df))
    return df


def verifier_splits(jeu):
    """Aucun patient partagé ; un seul séjour par patient en calibration et en test."""
    s = {n: charger_split(jeu, n) for n in ("train", "calib", "test")}
    for a, b in (("train", "calib"), ("train", "test"), ("calib", "test")):
        commun = set(s[a].patient_nbr) & set(s[b].patient_nbr)
        assert not commun, f"{len(commun)} patients à la fois dans {a} et {b}"
    for n in ("calib", "test"):
        assert s[n].patient_nbr.is_unique, f"Plusieurs séjours par patient dans {n}"
    return s


def dossier_resultats(jeu):
    d = RACINE / "results" if jeu == "reel" else RACINE / "results" / jeu
    (d / "predictions").mkdir(parents=True, exist_ok=True)
    (d / "intervalles").mkdir(parents=True, exist_ok=True)
    return d


def sauver_predictions(jeu, modele, nom, df, Q):
    assert Q.shape == (len(df), 5), f"Forme attendue (n, 5), reçue {Q.shape}"
    out = df[["encounter_id", "y"]].copy()
    out[QCOLS] = Q
    out.to_csv(dossier_resultats(jeu) / "predictions" / f"{modele}_{nom}.csv", index=False)


def lire_predictions(jeu, modele, nom, reference):
    """Lit un CSV de prédictions (le tien ou celui d'un camarade) et le contrôle."""
    p = pd.read_csv(dossier_resultats(jeu) / "predictions" / f"{modele}_{nom}.csv")
    attendu = ["encounter_id", "y"] + QCOLS
    assert list(p.columns) == attendu, f"{modele}_{nom} : colonnes {list(p.columns)} != {attendu}"
    assert p.encounter_id.is_unique, f"{modele}_{nom} : encounter_id en double"
    assert set(p.encounter_id) == set(reference.encounter_id), (
        f"{modele}_{nom} : pas les mêmes séjours que le split (ancien split ?)")
    p = p.set_index("encounter_id").loc[reference.encounter_id].reset_index()
    assert np.allclose(p.y, reference.y), f"{modele}_{nom} : la cible y diffère du split"
    assert np.isfinite(p[QCOLS].to_numpy()).all(), f"{modele}_{nom} : NaN ou infini"
    p[QCOLS] = np.sort(p[QCOLS].to_numpy(), axis=1)   # sécurité : pas de croisement
    return p


def ecrire_splits(jeu, parties):
    """Écrit data/splits/<jeu>_<partie>.csv (train, calib, test)."""
    d = RACINE / "data" / "splits"
    d.mkdir(parents=True, exist_ok=True)
    for nom, df in parties.items():
        df.to_csv(d / f"{jeu}_{nom}.csv", index=False)
        print(f"{jeu}_{nom}.csv : {len(df)} lignes")

