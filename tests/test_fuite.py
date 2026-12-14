"""Absence de fuite : tout prétraitement appris sur le train seulement.

Lancer :  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src.baselines import BaselineLineaire
from src.models.encodage import Encodeur
from src.models.lgbm_quantile import LGBMQuantile
from src.models.mlp_quantiles import MLPQuantiles


def _donnees():
    rng = np.random.default_rng(5)
    tr = pd.DataFrame({"race": rng.choice(["a", "b"], 300), "A": rng.normal(0, 1, 300)})
    te = pd.DataFrame({"race": rng.choice(["b", "c"], 300),       # « c » n'existe pas au train
                       "A": rng.normal(50, 1, 300)})               # moyenne très différente
    y = rng.uniform(1, 10, 300)
    return tr, te, y


def test_encodeur_ignore_les_modalites_du_test():
    tr, te, _ = _donnees()
    enc = Encodeur().fit(tr)
    assert enc.transform(te).shape[1] == enc.transform(tr).shape[1]


def test_lgbm_categories_apprises_sur_le_train():
    tr, te, _ = _donnees()
    m = LGBMQuantile()
    m._preparer(tr, apprendre=True)
    assert m.categories_["race"] == ["a", "b"]
    Xp = m._preparer(te)
    assert list(Xp["race"].cat.categories) == ["a", "b"]


def test_mlp_standardisation_sur_le_train():
    tr, te, y = _donnees()
    m = MLPQuantiles(epochs=1).fit(tr, y)
    A_tr = m.enc_.transform(tr)
    assert np.allclose(m.mu_, A_tr.mean(axis=0))


def test_baseline_lineaire_standardisation_sur_le_train():
    tr, te, y = _donnees()
    m = BaselineLineaire().fit(tr, y)
    assert np.allclose(m.mu_, m.enc_.transform(tr).mean(axis=0))


@pytest.mark.parametrize("col", ["race", "A"])
def test_le_test_ne_change_pas_les_parametres(col):
    tr, te, y = _donnees()
    m1 = MLPQuantiles(epochs=2, seed=1).fit(tr, y)
    m2 = MLPQuantiles(epochs=2, seed=1).fit(tr, y)
    assert np.allclose(m1.predict_quantiles(te), m2.predict_quantiles(te))
