"""Comparaison NGBoost Normal / LogNormal sur le jeu choisi (étape 3).

Entraîne les deux lois sur le train et mesure sur le test : log-vraisemblance moyenne,
pinball par quantile, couverture brute à 80 et 90 %, % de patients avec un quantile négatif.
Écrit results/<jeu>/comparaison_ngboost.csv.

Usage :  python scripts/comparaison_ngboost.py reel_jitter synth_hetero
"""
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src import metrics as m                                    # noqa: E402
from src.config import QCOLS, QUANTILES                         # noqa: E402
from src.io_utils import dossier_resultats, features, verifier_splits   # noqa: E402
from src.models.ngboost_model import NGBoostQuantiles           # noqa: E402


def comparer(jeu):
    s = verifier_splits(jeu)
    X = {n: d[features(jeu)] for n, d in s.items()}
    y = s["test"].y.to_numpy()
    lignes = []
    for loi in ("lognormal", "normal"):
        mod = NGBoostQuantiles(loi).fit(X["train"], s["train"].y)
        Q = mod.predict_quantiles(X["test"])
        ligne = dict(jeu=jeu, loi=loi, log_vraisemblance=round(mod.log_vraisemblance(X["test"], y), 4),
                     negatifs_pct=round(mod.taux_quantiles_negatifs(X["test"]), 2))
        for j, (c, q) in enumerate(zip(QCOLS, QUANTILES)):
            ligne[f"pinball_{c}"] = round(m.pinball(y, Q[:, j], q), 4)
        ligne["couv80"] = round(m.couverture(y, Q[:, 1], Q[:, 3]), 3)
        ligne["couv90"] = round(m.couverture(y, Q[:, 0], Q[:, 4]), 3)
        lignes.append(ligne)
    res = pd.DataFrame(lignes)
    res.to_csv(dossier_resultats(jeu) / "comparaison_ngboost.csv", index=False)
    return res


if __name__ == "__main__":
    for jeu in sys.argv[1:] or ["synth_hetero"]:
        print(comparer(jeu).to_string(index=False))
