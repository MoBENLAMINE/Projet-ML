# Durée de séjour hospitalier : intervalles de prédiction calibrés

Projet de Machine Learning, EMI 2026.
Équipe : Mohammed BENLAMINE, Salma SAMADI, Ikram MOUDNIBI.
Encadrant : Prof. Y. Lamrani Alaoui.

## Sommaire

1. [Objectif](#objectif)
2. [Données](#données)
3. [Installation](#installation)
4. [Structure du projet](#structure-du-projet)
5. [Découpage et absence de fuite](#découpage-et-absence-de-fuite)
6. [Reproduire les résultats](#reproduire-les-résultats)
7. [Méthodes](#méthodes)
8. [Résultats](#résultats)
9. [Interprétabilité](#interprétabilité)
10. [Déploiement : l'application](#déploiement--lapplication)
11. [Format d'échange](#format-déchange-contrat-commun)
12. [Répartition de l'équipe](#répartition-de-léquipe)
13. [Limites](#limites)

## Objectif

Prédire la **durée de séjour hospitalier** (`time_in_hospital`, en jours, de 1 à 14) d'un patient diabétique
à partir des informations connues à l'admission, et fournir un **intervalle de prédiction calibré** :
pour une cible de 80 % ou 90 %, l'intervalle doit contenir la vraie durée dans la proportion annoncée,
sans hypothèse forte sur la loi des erreurs.

Le projet compare une **baseline simple** à **quatre familles de modèles avancés**, chacun avec ses intervalles :

| Famille | Modèles | Intervalles |
|---|---|---|
| Baselines | médiane globale ; régression quantile linéaire | brut, CQR, CQR Mondrian |
| Arbres | LightGBM (quantiles 0,05 à 0,95), Quantile Regression Forest | brut, split conformal, CQR, CQR Mondrian |
| Distributions | NGBoost (loi log-normale et loi normale) | brut, CQR, CQR Mondrian |
| Réseau | Réseau multi-quantiles (numpy) | brut, CQR, CQR Mondrian |

Les jeux **synthétiques** (trois scénarios, loi connue) servent à contrôler les méthodes.

## Données

Jeu **« Diabetes 130-US Hospitals for Years 1999-2008 »** (UCI, id 296, licence CC BY 4.0).

1. Ouvrir la page : https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
2. Cliquer sur **Download** (fichier `diabetes+130-us+hospitals+for+years+1999-2008.zip`, 3 Mo).
3. Extraire `diabetic_data.csv` et le placer dans **`data/raw/diabetic_data.csv`**.

Le fichier fait 101 766 séjours et 50 colonnes (19 Mo). Il n'est pas versionné (`data/` est ignoré par git).
Les valeurs `?` désignent les manquantes. Citation : Strack et al., *BioMed Research International*, 2014 ;
DOI 10.24432/C5230J.

## Installation

Testé avec Python 3.14.5 (Windows). Les versions des bibliothèques sont figées dans `requirements.txt` (`==`).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Structure du projet

```
projet-ml/
├── main.py                    point d'entrée (voir Reproduire les résultats)
├── app.py                     application Streamlit de prédiction
├── verif_mapie.py             contrôle : notre CQR donne les mêmes bornes que MAPIE
├── README.md
├── requirements.txt
├── CHANGEMENTS.md             historique des modifications
├── src/
│   ├── config.py              constantes : graine, quantiles, niveaux, variables, variables interdites
│   ├── data.py                préparation du jeu réel UCI (Mohammed)
│   ├── synthetic.py           jeux synthétiques, trois scénarios (Ikram)
│   ├── metrics.py             pinball, couverture, largeur, interval score, MAE (Mohammed)
│   ├── baselines.py           médiane globale et régression quantile linéaire (étape 1)
│   ├── conformal.py           split conformal, CQR, CQR Mondrian (Salma)
│   ├── interpretation.py      SHAP et importance par permutation
│   ├── deploiement.py         modèle sauvegardé et fonction de prédiction
│   ├── io_utils.py            lecture des splits, écriture et contrôle des prédictions
│   └── models/
│       ├── lgbm_quantile.py   LightGBM quantiles (Salma)
│       ├── qrf.py             Quantile Regression Forest (Salma)
│       ├── ngboost_model.py   NGBoost log-normal (Ikram)
│       ├── mlp_quantiles.py   réseau multi-quantiles, numpy (Ikram)
│       └── encodage.py        one-hot des catégories, commun aux modèles d'Ikram
├── tests/                     pytest : tests (conformal, métriques, données, modèles, fuite, déploiement)
├── notebooks/
│   ├── 01_exploration.ipynb   analyse exploratoire, exécutée
│   └── 02_arbres_salma.ipynb, 04_conformel_salma.ipynb   notebooks de Salma
├── figures/                   figures de l'exploration et de l'interprétabilité
├── models/
│   └── modele_app.joblib      modèle déployé dans l'application (LightGBM + constantes CQR)
├── data/
│   ├── raw/                   diabetic_data.csv (à placer, non versionné)
│   └── splits/                train, calib, test (générés par preparer)
└── results/                   prédictions, intervalles, tableaux, interprétabilité (générés)
```

## Découpage et absence de fuite

**Découpage par patient** : tous les séjours d'un même `patient_nbr` sont dans la même partie.

- Train environ 60 %, calibration et test environ 20 % chacun. Graine **42**.
- Calibration et test : **un seul séjour par patient**, tiré au hasard. Le même patient ne pèse pas plusieurs
  fois dans l'évaluation.
- Le test ne sert à **aucun réglage**, la calibration non plus. Le réglage (LightGBM, QRF) se fait par
  validation croisée groupée par patient, sur le train uniquement.

**Variables** (connues à l'admission, scénario A) : `race`, `gender`, `age`, `admission_type_id`,
`admission_source_id`, `payer_code`, `medical_specialty`, `number_outpatient`, `number_emergency`,
`number_inpatient`. Les variables observées après l'admission (laboratoire, médicaments, diagnostics,
destination à la sortie) sont **exclues** : `io_utils.features` lève une erreur si elles apparaissent.

**Pas de fuite de prétraitement.** Chaque transformation qui apprend quelque chose (modalités, encodage,
moyenne et écart-type) est ajustée sur le **train seulement** :

| Prétraitement | Où | Ajusté sur |
|---|---|---|
| Modalités des catégories LightGBM | `LGBMQuantile._preparer` | train |
| One-hot et modalités rares (QRF, NGBoost, réseau, régression linéaire) | `Encodeur.fit` | train |
| Standardisation (réseau, régression linéaire) | `MLPQuantiles.fit`, `BaselineLineaire.fit` | train |
| Réglage LightGBM et QRF | validation croisée groupée | train |
| Constantes CQR (Q) et quantiles conformes | `conformal.py`, `calibrer` | calibration |

Les autres étapes (nettoyage `?` → `Inconnu`, tranches d'âge, découpage) sont ligne par ligne et ne
dépendent d'aucune statistique du jeu. `tests/test_fuite.py` vérifie que les modalités du test ne sont pas
apprises, que les moyennes sont celles du train, et que le test ne change pas un modèle entraîné.

## Reproduire les résultats

Depuis le dossier `projet-ml`, dans cet ordre :

```bash
python -m pytest -q                          # tous les tests doivent passer

# Synthétique (Ikram et Salma) : trois scénarios
python main.py preparer  --jeu synth
python verif_mapie.py                             # doit afficher « OK : même résultat que MAPIE »
for sc in synth_constante synth_hetero synth_bornee; do
    python main.py entrainer --jeu $sc
    python main.py ikram     --jeu $sc
    python main.py baseline  --jeu $sc
    python main.py conformel --jeu $sc
done
python scripts/tableau_avant_apres.py             # écrit results/tableau_avant_apres_<scénario>.csv

# Réel (Mohammed, Salma, Ikram)
python main.py preparer  --jeu reel
python main.py entrainer --jeu reel --reglage     # CV groupée, écrit results/meilleurs_parametres.json
python main.py ikram     --jeu reel
python main.py baseline  --jeu reel
python main.py conformel --jeu reel
python main.py shap      --jeu reel
python main.py interpreter --jeu reel

# Contrôle des ex æquo (cible entière, bruit de -0,5 à 0,5) : la version de référence des tableaux
python main.py entrainer --jeu reel --jitter
python main.py ikram     --jeu reel --jitter
python main.py baseline  --jeu reel --jitter
python main.py conformel --jeu reel --jitter

# Déploiement
python main.py deployer  --jeu reel --jitter
streamlit run app.py
```

- `--reglage` lance la validation croisée groupée (LightGBM et QRF) et écrit `results/meilleurs_parametres.json`.
  Sans cette option, ces paramètres sont rechargés depuis ce fichier. Sans fichier, les réglages par défaut sont
  utilisés. **Les tableaux de ce README utilisent les paramètres réglés** (voir « Paramètres réglés »). La variante
  `--jitter` réutilise le fichier du jeu de base.
- `ikram`, `baseline` : pas de réglage, entraînement sur le train seulement.
- Les graines sont fixées à 42. NGBoost et le réseau peuvent varier légèrement d'une machine à l'autre.
- `python main.py ikram` entraîne NGBoost avec deux lois (log-normale et normale) et le réseau ; ils apparaissent
  sous les noms `ngboost`, `ngboost_normal` et `mlp`.
- `interpreter` (SHAP et permutation) ré-entraîne LightGBM avec les réglages par défaut.

## Méthodes

- **Baseline médiane** : quantiles empiriques globaux de la cible sur le train. Même intervalle pour tous les
  patients, aucune variable.
- **Baseline linéaire** : régression quantile linéaire, une par quantile (statsmodels, méthode IRLS), sur les
  variables encodées et standardisées.
- **Split conformal** (LightGBM seulement) : intervalle `q50 ± Q`, Q est le quantile conforme des erreurs
  absolues sur la calibration. Même demi-largeur pour tous les patients.
- **CQR** (Romano et al., 2019) : intervalle `[q_bas(x) - Q ; q_haut(x) + Q]`, Q calé sur les scores
  `max(q_bas - y, y - q_haut)` de la calibration. Garantie de couverture marginale.
- **CQR Mondrian** : un Q par groupe (tranche d'âge, ou type d'admission). Un groupe de moins de 100 patients en
  calibration reprend le Q global.
- **Bornes physiques** : la cible réelle est comprise entre 1 et 14 jours. Les intervalles sont ramenés dans
  `[1 ; 14]` (`config.bornes`). Avec le jitter, les bornes sont `[0,5 ; 14,5]`.
- **Ex æquo** : la cible est un entier, donc beaucoup de scores valent exactement 0. Sans contrôle, le CQR
  peut donner exactement les mêmes bornes que le brut (c'est le cas pour LightGBM sans jitter). `--jitter`
  lève les ex æquo : ce sont les tableaux de référence.
- **Contrôle MAPIE** : `verif_mapie.py` vérifie que notre CQR donne les mêmes bornes que
  `mapie.ConformalizedQuantileRegressor` (écart < 1e-6 jour).

## Métriques

Dans `src/metrics.py` :

- **Couverture** : part des `y` dans `[lo ; hi]`. Cible 0,80 ou 0,90.
- **Largeur moyenne** : `mean(hi - lo)`, en jours. À couverture égale, plus petit est mieux.
- **Pinball** : perte des quantiles, par quantile (`results/tableau_pinball.csv`).
- **Interval score** (Winkler) : largeur + pénalité `2/α` × distance des observations manquées. C'est le
  critère qui combine couverture et largeur ; plus petit est mieux.
- **MAE** : erreur absolue entre quantile prédit et vrai quantile (synthétique seulement).
- **Couverture par groupe** : couverture et largeur par tranche d'âge et par type d'admission
  (`results/couverture_groupes.csv`).

## Paramètres réglés

Réglage par validation croisée **groupée par patient**, sur le train uniquement, critère pinball. Le test et la
calibration n'ont servi à aucun réglage. Fichier : `results/meilleurs_parametres.json`.

**LightGBM** (un modèle par quantile) :

| Quantile | learning_rate | n_estimators | num_leaves |
|---|---|---|---|
| 0.05 | 0.03 | 200 | 15 |
| 0.1 | 0.03 | 500 | 63 |
| 0.5 | 0.03 | 500 | 31 |
| 0.9 | 0.03 | 200 | 31 |
| 0.95 | 0.03 | 200 | 31 |

**QRF** : `min_samples_leaf` = 20.

## Croisement des quantiles

LightGBM entraîne un modèle par quantile : rien n'empêche, pour un patient, un quantile bas de dépasser un
quantile haut. Pourcentage de patients du test dont les quantiles se croisent **avant tri** :

| Jeu | Croisement |
|---|---|
| Réel | 0,24 % |
| Réel (jitter) | 0,65 % |
| Synthétique constante | 1,45 % |
| Synthétique hétéroscédastique | 1,27 % |
| Synthétique bornée | 5,15 % |

Ce taux est mesuré, puis les quantiles sont triés par patient (`io_utils.lire_predictions`). Les fichiers sont
`results/<jeu>/croisement.txt`.

## Résultats

### Jeu réel, avec contrôle des ex æquo (`--jitter`), test de 14 304 séjours

Couverture, largeur (en jours) et interval score sur le test, paramètres réglés. `brut` = quantiles du modèle
sans conformal, `split` = split conformal (LightGBM seulement), `cqr` = CQR. Les méthodes Mondrian sont dans
`results/reel_jitter/tableau_conforme.csv`.

| Modèle | Niveau | Méthode | Couverture | Largeur | Interval score |
|---|---|---|---|---|---|
| Baseline médiane | 80 % | brut | 0,795 | 7,52 | 10,09 |
| Baseline médiane | 80 % | cqr | 0,800 | 7,57 | 10,09 |
| Baseline linéaire | 80 % | brut | 0,791 | 7,10 | 9,73 |
| Baseline linéaire | 80 % | cqr | 0,796 | 7,16 | 9,72 |
| LightGBM | 80 % | brut | 0,783 | 6,94 | 9,67 |
| LightGBM | 80 % | split | 0,803 | 6,02 | 10,51 |
| LightGBM | 80 % | cqr | 0,797 | 7,09 | 9,66 |
| QRF | 80 % | brut | 0,796 | 7,13 | 9,72 |
| QRF | 80 % | cqr | 0,802 | 7,19 | 9,72 |
| NGBoost (log-normale) | 80 % | brut | 0,784 | 7,06 | 9,70 |
| NGBoost (log-normale) | 80 % | cqr | 0,798 | 7,22 | 9,69 |
| NGBoost (normale) | 80 % | brut | 0,856 | 7,15 | 9,90 |
| NGBoost (normale) | 80 % | cqr | 0,802 | 6,52 | 9,86 |
| Réseau | 80 % | brut | 0,797 | 7,07 | 9,76 |
| Réseau | 80 % | cqr | 0,800 | 7,10 | 9,76 |
| Baseline médiane | 90 % | brut | 0,899 | 9,93 | 11,61 |
| Baseline médiane | 90 % | cqr | 0,896 | 9,90 | 11,61 |
| Baseline linéaire | 90 % | brut | 0,900 | 9,42 | 11,26 |
| Baseline linéaire | 90 % | cqr | 0,899 | 9,42 | 11,26 |
| LightGBM | 90 % | brut | 0,893 | 9,23 | 11,18 |
| LightGBM | 90 % | split | 0,900 | 7,91 | 12,32 |
| LightGBM | 90 % | cqr | 0,898 | 9,26 | 11,18 |
| QRF | 90 % | brut | 0,899 | 9,36 | 11,31 |
| QRF | 90 % | cqr | 0,900 | 9,37 | 11,31 |
| NGBoost (log-normale) | 90 % | brut | 0,890 | 9,80 | 11,36 |
| NGBoost (log-normale) | 90 % | cqr | 0,900 | 9,90 | 11,36 |
| NGBoost (normale) | 90 % | brut | 0,917 | 8,43 | 11,77 |
| NGBoost (normale) | 90 % | cqr | 0,899 | 7,93 | 12,11 |
| Réseau | 90 % | brut | 0,895 | 9,24 | 11,33 |
| Réseau | 90 % | cqr | 0,897 | 9,26 | 11,33 |

**Lecture honnête.**
- Le CQR ramène la couverture à la cible à ±0,01 près pour tous les modèles. Le brut s'en écarte surtout pour
  LightGBM (0,783 à 80 %), NGBoost log-normale (0,784) et NGBoost normale (0,856).
- La **baseline médiane** est nettement moins bonne (interval score 10,09 à 80 %, contre 9,66 pour LightGBM CQR).
- La **baseline linéaire** est très proche des modèles avancés : 9,72 contre 9,66 à 80 %, et 11,26 contre 11,18
  à 90 %. Sur ce jeu, les modèles avancés n'apportent pas de gain net sur le score d'intervalle. Leur intérêt
  tient surtout aux intervalles adaptatifs.
- Le **split conformal** (LightGBM) donne les intervalles les plus étroits (6,02 jours à 80 %), avec une couverture
  proche de la cible, mais la même demi-largeur pour tous. Son interval score est plus mauvais (10,52 contre 9,66
  à 80 % ; 12,32 contre 11,18 à 90 %).
- **NGBoost normale** : la loi normale colle mal à une cible asymétrique. Le CQR rétablit la couverture, mais le
  score reste le moins bon des modèles (9,86 à 80 %, 12,11 à 90 %).
- Couverture par tranche d'âge (LightGBM, 80 %) : le CQR passe de 0,772 à 0,783 pour les 80 ans et plus, sans
  atteindre 0,80 : la garantie est marginale. Détail : `results/reel_jitter/couverture_groupes.csv`.

Figure avant / après CQR : `results/reel_jitter/avant_apres_cqr.png`.

### Pinball (jeu réel, jitter, test)

| Modèle | q05 | q10 | q50 | q90 | q95 |
|---|---|---|---|---|---|
| Baseline médiane | 0,182 | 0,347 | 1,126 | 0,662 | 0,399 |
| Baseline linéaire | 0,180 | 0,340 | 1,087 | 0,632 | 0,384 |
| LightGBM | 0,180 | 0,340 | 1,074 | 0,627 | 0,380 |
| QRF | 0,180 | 0,341 | 1,082 | 0,631 | 0,385 |
| NGBoost (log-normale) | 0,181 | 0,340 | 1,081 | 0,630 | 0,390 |
| NGBoost (normale) | 0,231 | 0,367 | 1,121 | 0,632 | 0,400 |
| Réseau | 0,182 | 0,343 | 1,086 | 0,634 | 0,385 |

### Jeux synthétiques (vraie loi connue)

Tableaux avant / après CQR complets (80 et 90 %) : `results/tableau_avant_apres_<scénario>.csv`.

**`synth_constante`** (constante), couverture à 80 % avant → après CQR : LightGBM 0,781 → 0,798, QRF 0,800 → 0,796, NGBoost (log-normale) 0,768 → 0,799, Réseau 0,796 → 0,797.

**`synth_hetero`** (hétéroscédastique), couverture à 80 % avant → après CQR : LightGBM 0,779 → 0,798, QRF 0,802 → 0,795, NGBoost (log-normale) 0,773 → 0,792, Réseau 0,796 → 0,799.

**`synth_bornee`** (bornée), couverture à 80 % avant → après CQR : LightGBM 0,877 → 0,877, QRF 0,922 → 0,922, NGBoost (log-normale) 0,783 → 0,788, Réseau 0,825 → 0,798.

Sur `synth_hetero`, MAE entre quantile prédit et vrai quantile (médiane) : NGBoost log-normale 0,098, baseline
linéaire 0,098, QRF 0,122, réseau 0,131, LightGBM 0,141 (`results/synth_hetero/ecart_vrais_quantiles.csv`).
Sur `synth_bornee`, les ex æquo font coïncider brut et CQR pour LightGBM et QRF (couverture 0,877 et 0,922 à
80 %) : c'est le cas que `--jitter` corrige.

Les tableaux complets sont dans `results/` (`tableau_conforme.csv`, `tableau_pinball.csv`,
`couverture_groupes.csv`), `results/reel_jitter/` pour le jitter, `results/<scénario>/` pour le synthétique.

## Exploration des données

`notebooks/01_exploration.ipynb` (exécuté) décrit les données avant toute modélisation. Points retenus :

- La cible est entière et asymétrique : la moitié des séjours dure de 2 à 6 jours (médiane 4), avec une queue
  jusqu'à 14 jours. Les valeurs entières expliquent les ex æquo.
- `weight` est manquant à 96,9 %, `medical_specialty` à 49,1 %, `payer_code` à 39,6 %.
- 23,5 % des patients ont plusieurs séjours. D'où le découpage par patient.
- Les corrélations avec la durée sont faibles : l'âge (0,12) et les séjours antérieurs (0,09) sont les plus
  fortes. Aucune variable seule n'explique la durée.
- Les parties ont des moyennes proches (4,40 au train, 4,31 en calibration, 4,30 en test). Le test de
  Kolmogorov-Smirnov donne p = 0,009 : elles ne sont pas identiques, parce que le train garde tous les séjours
  alors que calibration et test n'en gardent qu'un par patient.

## Interprétabilité

Consigne du cours : SHAP, importance par permutation ou analyse des erreurs. Ce projet fait les deux premières.

- **SHAP** : valeurs de Shapley exactes pour les arbres, calculées par LightGBM (`pred_contrib`), sur le
  modèle de la médiane, jeu de test. Impact moyen absolu, en jours :

| Variable | SHAP moyen (jours) |
|---|---|
| Âge | 0,225 |
| Spécialité du médecin admettant | 0,223 |
| Assureur | 0,150 |
| Séjours hospitaliers antérieurs | 0,121 |
| Source d'admission | 0,091 |
| Type d'admission | 0,063 |
| Sexe | 0,037 |
| Origine (race) | 0,029 |
| Visites ambulatoires antérieures | 0,015 |
| Passages aux urgences antérieurs | 0,010 |

- **Importance par permutation** : on mélange une variable sur la calibration et on mesure la hausse de
  l'erreur absolue de la médiane. Résultat : la spécialité (+0,084 jour), l'âge (+0,043), la source (+0,024)
  et l'assureur (+0,017) comptent le plus. Les variables de visites antérieures ne comptent presque pas.

Les deux méthodes ne donnent pas le même classement : SHAP répartit l'effet entre variables corrélées,
la permutation mesure ce qui se perd quand une variable est brouillée. Figure : `figures/reel_interpretation.png`.
Fichiers : `results/interpretation/`.

## Déploiement : l'application

Une application Streamlit permet d'entrer les caractéristiques d'un patient et d'obtenir la durée médiane
estimée et les intervalles à 80 % et 90 %.

```bash
python main.py deployer --jeu reel --jitter   # crée models/modele_app.joblib
streamlit run app.py                           # ouvre l'application dans le navigateur
```

- Le modèle déployé est LightGBM entraîné sur le train, avec les paramètres réglés. Les constantes CQR (Q) viennent
  de la calibration (affichées par `deployer`). Le test n'intervient pas.
- La logique de prédiction est dans `src/deploiement.py` (`predire`), testée dans `tests/test_deploiement.py`.
  L'application n'en fait qu'appeler la fonction.
- Une garantie de couverture à 80 % vaut en moyenne sur l'ensemble des patients, pas pour un patient donné.
  L'application le rappelle.
- Outil pédagogique : ce n'est pas un avis médical.

## Format d'échange (contrat commun)

- `results/predictions/<modele>_<calib|test>.csv` : colonnes `encounter_id, y, q05, q10, q50, q90, q95`.
  Modèles : `lgbm`, `qrf`, `ngboost`, `mlp`, `baseline_mediane`, `baseline_lineaire`.
- `results/intervalles/<modele>__<methode>_test.csv` : colonnes `encounter_id, y, lo80, hi80, lo90, hi90`.
  Méthodes : `brut`, `split` (LightGBM seulement), `cqr`, `mondrian_age`, `mondrian_admission`.
- Les résultats synthétiques sont dans `results/<scenario>/`, le jitter dans `results/reel_jitter/`.
- `io_utils.lire_predictions` contrôle les colonnes, les identifiants, la cible et l'absence de NaN, puis
  trie les quantiles pour éviter les croisements.

## Répartition de l'équipe

- **Mohammed BENLAMINE** : données (`src/data.py`), métriques (`src/metrics.py`), étape 1 (baselines),
  étape 5 (comparaison finale), assemblage du rapport.
- **Salma SAMADI** : LightGBM, QRF, split conformal, CQR et CQR Mondrian (`src/conformal.py`), réglage par validation croisée groupée, README et reproductibilité.
- **Ikram MOUDNIBI** : jeux synthétiques (`src/synthetic.py`), NGBoost, réseau multi-quantiles,
  assemblage des diapositives.

## Limites

- Le jeu couvre 1999-2008, dans 130 hôpitaux américains. La généralisation à un autre contexte n'est pas testée.
- La garantie de la CQR est **marginale** : elle tient en moyenne, pas pour chaque patient. Les couvertures par
  groupe (`couverture_groupes.csv`) montrent des écarts, notamment pour les 80 ans et plus.
- Les variables sont celles connues à l'admission. Des variables de laboratoire ou de médicaments donneraient
  de meilleures prédictions, mais elles ne sont connues qu'après l'admission.
- Les modèles avancés ne battent que peu la régression linéaire quantile sur le score d'intervalle (voir
  Résultats). Le gain réel tient surtout aux intervalles adaptatifs.
- La régression linéaire quantile atteint la limite de 2000 itérations pour un quantile (avertissement
  statsmodels) : le résultat est utilisable, mais pas parfaitement convergé.
- Le réseau multi-quantiles est écrit en numpy pur (PyTorch n'était pas disponible dans l'environnement de
  travail). Ses réglages sont fixes, sans recherche d'hyperparamètres.
- Seuls LightGBM et QRF sont réglés. NGBoost et le réseau ne le sont pas. Un réglage par validation croisée groupée sur le train pourrait
  changer le classement.