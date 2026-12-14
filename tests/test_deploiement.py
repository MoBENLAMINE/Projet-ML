"""Lancer :  python -m pytest -q"""
import numpy as np
import pandas as pd

from src.deploiement import calibrer, predire
from src.models.lgbm_quantile import LGBMQuantile


def _artefact():
    rng = np.random.default_rng(7)
    n = 600
    X = pd.DataFrame({"race": rng.choice(["a", "b"], n), "age": rng.integers(0, 10, n),
                      "number_inpatient": rng.poisson(0.5, n)})
    y = np.clip(np.round(np.exp(0.5 + 0.1 * X.age + 0.2 * rng.normal(size=n))), 1, 14)
    tr, cal = slice(0, 400), slice(400, 600)
    modele = LGBMQuantile().fit(X.iloc[tr], y[tr])
    Q = calibrer(modele, X.iloc[cal], y[cal], (1.0, 14.0))
    return dict(modele=modele, Q=Q, bornes=(1.0, 14.0), features=list(X.columns),
                categories=modele.categories_)


def test_predire_ordre_et_bornes():
    art = _artefact()
    p = predire(art, {"race": "a", "age": 5, "number_inpatient": 1})
    assert set(p) == {"mediane", "lo80", "hi80", "lo90", "hi90"}
    assert 1 <= p["lo90"] <= p["lo80"] <= p["mediane"] <= p["hi80"] <= p["hi90"] <= 14


def test_modalite_inconnue_ne_plante_pas():
    art = _artefact()
    p = predire(art, {"race": "jamais_vu", "age": 2, "number_inpatient": 0})
    assert np.isfinite(p["mediane"])
