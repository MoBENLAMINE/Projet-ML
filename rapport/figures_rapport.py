"""Figures et tableaux de la partie de Mohammed (introduction, parties 1, 2, 3 et 9).

Tout est relu depuis data/ et results/ : aucun chiffre n'est recopié à la main.
Prérequis (depuis le dossier du projet) :
    python main.py preparer --jeu reel
    python main.py {entrainer,ikram,baseline,conformel} --jeu reel
    python main.py {entrainer,ikram,baseline,conformel} --jeu reel --jitter
    python main.py interpreter --jeu reel
    python main.py preparer --jeu synth
    python main.py {entrainer,ikram,baseline,conformel} --jeu synth_hetero
Usage :
    python rapport/figures_rapport.py
Sorties : rapport/figures/*.pdf et rapport/tableaux/*.tex
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
RES = RACINE / "results"
FIG = RACINE / "rapport" / "figures"
TAB = RACINE / "rapport" / "tableaux"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

NOMS = {"baseline_mediane": "Baseline médiane", "baseline_lineaire": "Rég. quantile linéaire",
        "lgbm": "LightGBM", "qrf": "QRF", "ngboost": "NGBoost", "mlp": "Réseau multi-quantiles"}
ORDRE = list(NOMS)
METH = {"brut": "brut", "split": "split conformal", "cqr": "CQR",
        "mondrian_age": "CQR Mondrian (âge)", "mondrian_admission": "CQR Mondrian (admission)"}
ADMISSION = {"1": "Urgence (1)", "2": "Urgent (2)", "3": "Programmée (3)", "5": "Non disponible (5)",
             "6": "NULL (6)", "8": "Non renseignée (8)", "4": "Nouveau-né (4)", "7": "Trauma (7)"}
COULEURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight"})


def nombre(v, d=3):
    """Nombre au format français pour LaTeX : virgule décimale, sans « -0 »."""
    v = round(float(v), d) + 0.0
    return f"{v:.{d}f}".replace("-0.000", "0.000").replace(".", "{,}")


def ecrire(nom, texte):
    (TAB / nom).write_text(texte, encoding="utf-8")


# ---------------------------------------------------------------- partie 2 : données
def donnees():
    df = pd.read_csv(RACINE / "data/raw/diabetic_data.csv", na_values="?",
                     keep_default_na=False, low_memory=False)
    y = df.time_in_hospital

    # distribution de la cible
    fig, ax = plt.subplots(figsize=(6, 3))
    p = y.value_counts(normalize=True).sort_index() * 100
    ax.bar(p.index, p.values, color=COULEURS[0])
    ax.axvline(y.median(), color="black", ls="--", lw=1, label=f"médiane = {y.median():.0f} j")
    ax.axvline(y.mean(), color=COULEURS[3], ls=":", lw=1.5, label=f"moyenne = {y.mean():.2f} j")
    ax.set_xlabel("Durée de séjour (jours)")
    ax.set_ylabel("% des séjours")
    ax.set_xticks(range(1, 15))
    ax.legend(frameon=False)
    fig.savefig(FIG / "cible.pdf")
    plt.close(fig)

    # durée selon l'âge et le type d'admission
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    age = df.groupby("age").time_in_hospital.mean()
    axes[0].bar(range(len(age)), age.values, color=COULEURS[0])
    axes[0].set_xticks(range(len(age)), [a.strip("[)").replace("-", "–") for a in age.index], rotation=45)
    axes[0].set_xlabel("Tranche d'âge (ans)")
    axes[0].set_ylabel("Durée moyenne (jours)")
    adm = df.groupby("admission_type_id").time_in_hospital.agg(["mean", "count"])
    adm = adm[adm["count"] >= 100]
    axes[1].bar([ADMISSION[str(i)] for i in adm.index], adm["mean"], color=COULEURS[1])
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_xlabel("Type d'admission (code)")
    for ax in axes:
        ax.set_ylim(0, 5.5)
    fig.savefig(FIG / "age_admission.pdf")
    plt.close(fig)

    # valeurs manquantes
    manq = (df.isna().mean() * 100).sort_values(ascending=False)
    manq = manq[manq > 0]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(manq.index[::-1], manq.values[::-1], color=COULEURS[2])
    for i, v in enumerate(manq.values[::-1]):
        ax.text(v + 1, i, f"{v:.1f} %".replace(".", ","), va="center", fontsize=8)
    ax.set_xlabel("% de valeurs manquantes")
    ax.set_xlim(0, 110)
    fig.savefig(FIG / "manquants.pdf")
    plt.close(fig)

    # tableau des parties
    lignes = []
    for part, nom in (("train", "Entraînement"), ("calib", "Calibration"), ("test", "Test")):
        s = pd.read_csv(RACINE / f"data/splits/reel_{part}.csv")
        lignes.append(f"{nom} & {len(s):,} & {s.patient_nbr.nunique():,} & {nombre(s.y.mean(), 2)} "
                      f"& {s.y.median():.0f} \\\\".replace(",", "\\,").replace("{\\,}", "{,}"))
    ecrire("splits.tex", "\n".join(lignes) + "\n")

    stats = {"n": len(df), "patients": df.patient_nbr.nunique(),
             "multi": (df.patient_nbr.value_counts() > 1).mean() * 100,
             "moyenne": y.mean(), "ecart": y.std(), "asym": y.skew()}
    print("Données :", {k: round(v, 3) for k, v in stats.items()})


# ---------------------------------------------------------------- partie 9 : résultats
def tableau_conforme(dossier):
    t = pd.read_csv(dossier / "tableau_conforme.csv")
    t["ordre"] = t.modele.map(ORDRE.index)
    return t


def resultats_principaux():
    t = tableau_conforme(RES / "reel_jitter")
    for niveau in (80, 90):
        d = t[(t.niveau == niveau) & t.methode.isin(["brut", "split", "cqr"])]
        d = d.sort_values(["ordre", "methode"], key=lambda c: c.map({"brut": 0, "split": 1, "cqr": 2})
                          if c.name == "methode" else c)
        meilleur = d[d.methode == "cqr"].winkler.min()
        lignes = []
        for _, r in d.iterrows():
            score = nombre(r.winkler, 2)
            if r.methode == "cqr" and np.isclose(r.winkler, meilleur):
                score = f"\\textbf{{{score}}}"
            lignes.append(f"{NOMS[r.modele]} & {METH[r.methode]} & {nombre(r.couverture)} & "
                          f"{nombre(r.largeur, 2)} & {score} \\\\")
        ecrire(f"resultats_{niveau}.tex", "\n".join(lignes) + "\n")

    # figure : couverture, largeur, score après CQR, aux deux niveaux
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for i, niveau in enumerate((80, 90)):
        d = t[(t.niveau == niveau) & (t.methode == "cqr")].sort_values("ordre")
        sp = t[(t.niveau == niveau) & (t.methode == "split")]
        noms = [NOMS[m] for m in d.modele] + ["Split conformal\n(LightGBM)"]
        coul = COULEURS[:len(d)] + ["#7f7f7f"]
        for ax, col, titre in zip(axes[i], ["couverture", "largeur", "winkler"],
                                  ["Couverture", "Largeur moyenne (jours)", "Interval score (jours)"]):
            vals = list(d[col]) + list(sp[col])
            ax.barh(noms[::-1], vals[::-1], color=coul[::-1])
            ax.set_title(f"{titre}, {niveau} %", fontsize=10)
            if col == "couverture":
                ax.axvline(niveau / 100, color="black", ls="--", lw=1)
                ax.set_xlim(niveau / 100 - 0.03, niveau / 100 + 0.02)
            else:
                ax.set_xlim(min(vals) * 0.9, max(vals) * 1.03)
            if ax is not axes[i][0]:
                ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(FIG / "resultats_cqr.pdf")
    plt.close(fig)

    # tableau sans jitter, 80 %, brut et CQR
    s = tableau_conforme(RES)
    d = s[(s.niveau == 80) & s.methode.isin(["brut", "cqr"])].sort_values(["ordre", "methode"])
    lignes = []
    for m in ORDRE:
        b = d[(d.modele == m) & (d.methode == "brut")].iloc[0]
        c = d[(d.modele == m) & (d.methode == "cqr")].iloc[0]
        lignes.append(f"{NOMS[m]} & {nombre(b.couverture)} & {nombre(c.couverture)} & "
                      f"{nombre(b.largeur, 2)} & {nombre(c.largeur, 2)} \\\\")
    ecrire("sans_jitter_80.tex", "\n".join(lignes) + "\n")


def pinball():
    for dossier, nom in ((RES / "reel_jitter", "pinball_jitter.tex"), (RES, "pinball.tex")):
        p = pd.read_csv(dossier / "tableau_pinball.csv").pivot(index="modele", columns="quantile",
                                                               values="pinball")
        p = p.loc[ORDRE]
        lignes = []
        for m, r in p.iterrows():
            cases = []
            for q in ["q05", "q10", "q50", "q90", "q95"]:
                v = nombre(r[q])
                cases.append(f"\\textbf{{{v}}}" if np.isclose(r[q], p[q].min()) else v)
            lignes.append(f"{NOMS[m]} & " + " & ".join(cases) + " \\\\")
        ecrire(nom, "\n".join(lignes) + "\n")


def groupes():
    g = pd.read_csv(RES / "reel_jitter" / "couverture_groupes.csv", dtype={"groupe": str})
    g = g[(g.modele == "lgbm") & (g.niveau == 80)]
    ordre_age = ["<40", "40-59", "60-69", "70-79", "80+"]
    meths = ["brut", "split", "cqr", "mondrian_age", "mondrian_admission"]

    for var, ordre, nom in (("age", ordre_age, "groupes_age.tex"),
                            ("admission", None, "groupes_admission.tex")):
        d = g[g.variable == var]
        cov = d.pivot(index="groupe", columns="methode", values="couverture")
        n = d.groupby("groupe").n.first()
        # groupes de moins de 50 patients au test : couverture trop instable pour être lue
        ordre = ordre or [k for k in n.sort_values(ascending=False).index if n[k] >= 50]
        lignes = []
        for k in ordre:
            lib = ADMISSION.get(k, k) if var == "admission" else k.replace("<", "$<$")
            cases = [nombre(cov.loc[k, m]) for m in meths]
            lignes.append(f"{lib} & {n[k]:,} & ".replace(",", "\\,") + " & ".join(cases) + " \\\\")
        ecrire(nom, "\n".join(lignes) + "\n")

    # figure : couverture par tranche d'âge
    d = g[g.variable == "age"]
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(ordre_age))
    for j, m in enumerate(["brut", "split", "cqr", "mondrian_age"]):
        v = d[d.methode == m].set_index("groupe").couverture.reindex(ordre_age)
        ax.bar(x + (j - 1.5) * 0.2, v.values, width=0.2, label=METH[m], color=COULEURS[j])
    ax.axhline(0.80, color="black", ls="--", lw=1)
    ax.set_xticks(x, [a + " ans" for a in ordre_age])
    ax.set_ylim(0.70, 0.90)
    ax.set_ylabel("Couverture (cible 0,80)")
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(FIG / "groupes_age.pdf")
    plt.close(fig)


def largeurs():
    """Adaptativité : distribution des largeurs CQR et split (LightGBM, 80 %, jitter)."""
    cqr = pd.read_csv(RES / "reel_jitter" / "intervalles" / "lgbm__cqr_test.csv")
    split = pd.read_csv(RES / "reel_jitter" / "intervalles" / "lgbm__split_test.csv")
    lc, ls_ = cqr.hi80 - cqr.lo80, split.hi80 - split.lo80
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bins = np.linspace(0, 12, 49)
    ax.hist(ls_, bins=bins, alpha=0.7, label="split conformal", color="#7f7f7f")
    ax.hist(lc, bins=bins, alpha=0.7, label="CQR", color=COULEURS[2])
    ax.set_xlabel("Largeur de l'intervalle à 80 % (jours)")
    ax.set_ylabel("Nombre de patients")
    ax.legend(frameon=False)
    fig.savefig(FIG / "largeurs.pdf")
    plt.close(fig)
    print(f"Largeurs CQR : {lc.min():.2f} à {lc.max():.2f} j, écart-type {lc.std():.2f} ; "
          f"split : {ls_.min():.2f} à {ls_.max():.2f} j, écart-type {ls_.std():.2f}")


def interpretation():
    shap = pd.read_csv(RES / "interpretation" / "reel_shap_mediane.csv", index_col=0).iloc[:, 0]
    perm = pd.read_csv(RES / "interpretation" / "reel_permutation_mediane.csv", index_col=0).iloc[:, 0]
    lib = {"age": "Âge", "medical_specialty": "Spécialité du médecin", "payer_code": "Assureur",
           "number_inpatient": "Séjours antérieurs", "admission_source_id": "Source d'admission",
           "admission_type_id": "Type d'admission", "gender": "Sexe", "race": "Origine",
           "number_outpatient": "Visites ambulatoires", "number_emergency": "Passages aux urgences"}
    lignes = [f"{lib[v]} & {nombre(shap[v])} & {nombre(perm.get(v, 0.0))} \\\\" for v in shap.index]
    ecrire("interpretation.tex", "\n".join(lignes) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    ordre = shap.index[::-1]
    axes[0].barh([lib[v] for v in ordre], shap[ordre], color=COULEURS[0])
    axes[0].set_title("SHAP : impact moyen absolu (jours)", fontsize=10)
    axes[1].barh([lib[v] for v in ordre], perm.reindex(ordre).fillna(0), color=COULEURS[1])
    axes[1].set_title("Permutation : hausse de l'erreur (jours)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "interpretation.pdf")
    plt.close(fig)


def synthetique():
    t = tableau_conforme(RES / "synth_hetero")
    d = t[(t.niveau == 80) & t.methode.isin(["brut", "cqr"])]
    v = pd.read_csv(RES / "synth_hetero" / "ecart_vrais_quantiles.csv").set_index("modele")
    lignes = []
    for m in ORDRE:
        b = d[(d.modele == m) & (d.methode == "brut")].iloc[0]
        c = d[(d.modele == m) & (d.methode == "cqr")].iloc[0]
        lignes.append(f"{NOMS[m]} & {nombre(b.couverture)} & {nombre(c.couverture)} & "
                      f"{nombre(c.winkler, 2)} & {nombre(v.loc[m, 'mae_q50'])} \\\\")
    ecrire("synthetique.tex", "\n".join(lignes) + "\n")


if __name__ == "__main__":
    donnees()
    resultats_principaux()
    pinball()
    groupes()
    largeurs()
    interpretation()
    synthetique()
    print("Figures :", sorted(p.name for p in FIG.glob("*.pdf")))
    print("Tableaux :", sorted(p.name for p in TAB.glob("*.tex")))
