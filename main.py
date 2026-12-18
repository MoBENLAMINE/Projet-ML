"""Partie de Salma. Usage (depuis le dossier projet-ml) :
    python main.py preparer   --jeu synth     (ou --jeu reel)
    python main.py entrainer  --jeu synth_hetero [--reglage]
    python main.py ikram      --jeu synth_hetero     (NGBoost et réseau multi-quantiles)
    python main.py conformel  --jeu synth_hetero
    python main.py shap       --jeu reel
Contrôle des ex æquo : ajouter --jitter à "entrainer", "ikram" ou "conformel".
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import conformal as cf
from src.config import NIVEAUX, QCOLS, QUANTILES, SEED, bornes
from src.baselines import BaselineLineaire, BaselineMediane
from src.deploiement import construire_artefact
from src.interpretation import interpreter
from src.data import preparer_reel
from src.synthetic import preparer_synthetique
from src.io_utils import (dossier_resultats, features, lire_predictions,
                          sauver_predictions, verifier_splits)
from src.models.lgbm_quantile import LGBMQuantile
from src.models.mlp_quantiles import MLPQuantiles
from src.models.ngboost_model import NGBoostQuantiles
from src.models.qrf import QRF, regler_qrf

from src import metrics as m


def preparer(jeu):
    preparer_reel() if jeu == "reel" else preparer_synthetique()


def entrainer(jeu, reglage=False):
    s = verifier_splits(jeu)
    X = {n: d[features(jeu)] for n, d in s.items()}
    tr = s["train"]
    res = dossier_resultats(jeu)
    # la variante jitter réutilise les paramètres réglés sur le jeu de base
    fichier = dossier_resultats(jeu.removesuffix("_jitter")) / "meilleurs_parametres.json"

    lgbm, feuille = LGBMQuantile(), 50
    if reglage:
        print("Réglage LightGBM (CV groupée)...")
        lgbm.regler(X["train"], tr.y, tr.patient_nbr)
        print("Réglage QRF (CV groupée)...")
        feuille = regler_qrf(X["train"], tr.y, tr.patient_nbr)
        fichier.write_text(json.dumps({"lgbm": lgbm.params, "qrf": feuille}, indent=2))
    elif fichier.exists():
        p = json.loads(fichier.read_text())
        lgbm = LGBMQuantile({float(k): v for k, v in p["lgbm"].items()})
        feuille = p["qrf"]
        print("Paramètres réglés rechargés.")

    lgbm.fit(X["train"], tr.y)
    qrf = QRF(min_samples_leaf=feuille).fit(X["train"], tr.y)
    for nom in ("calib", "test"):
        sauver_predictions(jeu, "lgbm", nom, s[nom], lgbm.predict_quantiles(X[nom]))
        sauver_predictions(jeu, "qrf", nom, s[nom], qrf.predict_quantiles(X[nom]))
    taux = lgbm.taux_croisement(X["test"])
    (res / "croisement.txt").write_text(f"LightGBM, % de patients avec croisement avant tri : {taux:.2f}\n")
    print(f"Croisement LightGBM avant tri : {taux:.2f} %")
    return lgbm


def entrainer_ikram(jeu):
    """Partie d'Ikram : NGBoost (log-normal) et réseau multi-quantiles.

    Réglages fixes, entraînement sur le train seulement. Écrit les prédictions au même format
    que LightGBM et QRF, pour que `conformel` les traite de la même façon.
    """
    s = verifier_splits(jeu)
    X = {n: d[features(jeu)] for n, d in s.items()}
    tr = s["train"]
    # ngboost = loi log-normale (nom conservé), ngboost_normal = comparaison avec la loi normale
    for nom, modele in (("ngboost", NGBoostQuantiles("lognormal")),
                        ("ngboost_normal", NGBoostQuantiles("normal")),
                        ("mlp", MLPQuantiles())):
        print(f"Entraînement {nom}...")
        if nom == "mlp":      # validation tirée du train, par patient
            modele.fit(X["train"], tr.y, groupes=tr.patient_nbr)
            print(f"  early stopping : epoque retenue {modele.epoque_retenue_} sur {len(modele.historique_)} faites")
        else:
            modele.fit(X["train"], tr.y)
        for part in ("calib", "test"):
            sauver_predictions(jeu, nom, part, s[part], modele.predict_quantiles(X[part]))


def entrainer_baseline(jeu):
    """Étape 1 : baselines simples (médiane globale, régression quantile linéaire).

    Elles s'évaluent comme les autres modèles : brut et CQR, pinball, couverture, largeur.
    """
    s = verifier_splits(jeu)
    X = {n: d[features(jeu)] for n, d in s.items()}
    tr = s["train"]
    for nom, modele in (("baseline_mediane", BaselineMediane()), ("baseline_lineaire", BaselineLineaire())):
        print(f"Entraînement {nom}...")
        modele.fit(X["train"], tr.y)
        for part in ("calib", "test"):
            sauver_predictions(jeu, nom, part, s[part], modele.predict_quantiles(X[part]))


def _groupes(jeu, df):
    """Sous-groupes pour la couverture conditionnelle."""
    if jeu.startswith("reel"):
        # accepte l'âge ordinal (0 à 9) comme le texte "[70-80)"
        a = df.age.astype(str).str.extract(r"(\d+)")[0].astype(int)
        a = a // 10 if a.max() > 9 else a
        age = pd.cut(a, [-1, 3, 5, 6, 7, 9],
                     labels=["<40", "40-59", "60-69", "70-79", "80+"]).astype(str)
        adm = df.admission_type_id.astype(str)
    else:
        age = pd.cut(df.A, [0, 40, 60, 70, 80, 91],
                     labels=["<40", "40-59", "60-69", "70-79", "80+"]).astype(str)
        adm = df.U.astype(str)
    return {"age": np.asarray(age), "admission": np.asarray(adm)}


def conformel(jeu):
    s = verifier_splits(jeu)
    cal, te = s["calib"], s["test"]
    res = dossier_resultats(jeu)
    bmin, bmax = bornes(jeu)
    modeles = sorted(f.name[:-len("_calib.csv")] for f in (res / "predictions").glob("*_calib.csv"))
    assert modeles, "Aucune prédiction : lance d'abord 'entrainer'."
    print("Modèles trouvés :", ", ".join(modeles))
    G_cal, G_te = _groupes(jeu, cal), _groupes(jeu, te)
    lignes, lignes_g, lignes_pin, lignes_vrai = [], [], [], []

    for mod in modeles:
        pc = lire_predictions(jeu, mod, "calib", cal)
        pt = lire_predictions(jeu, mod, "test", te)
        for c, q in zip(QCOLS, QUANTILES):
            lignes_pin.append(dict(modele=mod, quantile=c, pinball=m.pinball(te.y, pt[c], q)))
        sorties = {}
        for niveau, (alpha, bas, haut) in NIVEAUX.items():
            methodes = {
                "brut": cf._finaliser(pt[bas].to_numpy(), pt[haut].to_numpy(), bmin, bmax),
                "cqr": cf.cqr(pc[bas], pc[haut], cal.y, pt[bas], pt[haut], alpha, bmin, bmax)[:2],
            }
            for g in ("age", "admission"):
                methodes[f"mondrian_{g}"] = cf.cqr_mondrian(
                    pc[bas], pc[haut], cal.y, G_cal[g], pt[bas], pt[haut], G_te[g], alpha,
                    borne_min=bmin, borne_max=bmax)[:2]
            if mod == "lgbm":
                methodes["split"] = cf.split_conformal(
                    pc.q50, cal.y, pt.q50, alpha, bmin, bmax)[:2]
            for meth, (lo, hi) in methodes.items():
                d = sorties.setdefault(meth, te[["encounter_id", "y"]].copy())
                d[f"lo{niveau}"], d[f"hi{niveau}"] = lo, hi
                lignes.append(dict(modele=mod, methode=meth, niveau=niveau,
                                   couverture=m.couverture(te.y, lo, hi),
                                   largeur=m.largeur(lo, hi),
                                   winkler=m.winkler(te.y, lo, hi, alpha)))
                for g, vals in G_te.items():
                    for v in np.unique(vals):
                        k = vals == v
                        lignes_g.append(dict(modele=mod, methode=meth, niveau=niveau, variable=g,
                                             groupe=v, n=int(k.sum()),
                                             couverture=m.couverture(te.y[k], lo[k], hi[k]),
                                             largeur=m.largeur(lo[k], hi[k])))
        for meth, d in sorties.items():
            d.to_csv(res / "intervalles" / f"{mod}__{meth}_test.csv", index=False)
        if "vrai_q10" in te.columns:     # synthétique : erreur par rapport aux vrais quantiles
            lignes_vrai.append(dict(modele=mod, **{
                f"mae_{c}": float(np.mean(np.abs(pt[c] - te["vrai_" + c]))) for c in QCOLS}))

    tab = pd.DataFrame(lignes).sort_values(["niveau", "modele", "methode"])
    tab.to_csv(res / "tableau_conforme.csv", index=False)
    pd.DataFrame(lignes_g).to_csv(res / "couverture_groupes.csv", index=False)
    pd.DataFrame(lignes_pin).to_csv(res / "tableau_pinball.csv", index=False)
    if lignes_vrai:
        pd.DataFrame(lignes_vrai).to_csv(res / "ecart_vrais_quantiles.csv", index=False)
    figure(tab, res)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return tab


def figure(tab, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = tab[(tab.niveau == 80) & tab.methode.isin(["brut", "split", "cqr"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, titre in zip(axes, ["couverture", "largeur"],
                              ["Couverture (cible 0,80)", "Largeur moyenne (jours)"]):
        t.pivot(index="modele", columns="methode", values=col).plot.bar(ax=ax, rot=0)
        ax.set_title(titre)
        ax.set_xlabel("")
    axes[0].axhline(0.80, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(res / "avant_apres_cqr.png", dpi=150)
    plt.close(fig)


def shap_largeur(jeu):
    s = verifier_splits(jeu)
    lgbm = entrainer(jeu)
    contrib = lgbm.contributions_largeur(s["test"][features(jeu)])
    imp = contrib.abs().mean().sort_values(ascending=False)
    res = dossier_resultats(jeu)
    imp.to_csv(res / "shap_largeur.csv", header=["impact_moyen_jours"])
    print("\nCe qui fait varier la largeur (q90 - q10), en jours :")
    print(imp.round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["preparer", "entrainer", "ikram", "baseline", "conformel", "shap", "interpreter", "deployer"])
    p.add_argument("--jeu", default="synth_hetero",
                   choices=["synth", "synth_constante", "synth_hetero", "synth_bornee", "reel"])
    p.add_argument("--reglage", action="store_true")
    p.add_argument("--jitter", action="store_true")
    a = p.parse_args()
    if a.jitter:
        assert a.jeu in ("reel", "synth_bornee"), "--jitter : seulement pour une cible entière"
        assert a.action in ("entrainer", "ikram", "baseline", "conformel", "deployer"), "--jitter : entrainer, ikram, baseline, conformel ou deployer"
        a.jeu += "_jitter"
    np.random.seed(SEED)
    if a.action == "preparer":
        preparer(a.jeu)
    else:
        assert a.jeu != "synth", "Choisis un scénario : synth_constante, synth_hetero ou synth_bornee"
        {"entrainer": lambda: entrainer(a.jeu, a.reglage),
         "ikram": lambda: entrainer_ikram(a.jeu),
         "baseline": lambda: entrainer_baseline(a.jeu),
         "interpreter": lambda: interpreter(a.jeu),
         "deployer": lambda: print("Modèle sauvegardé :", construire_artefact(a.jeu)["Q"]),
         "conformel": lambda: conformel(a.jeu),
         "shap": lambda: shap_largeur(a.jeu)}[a.action]()
