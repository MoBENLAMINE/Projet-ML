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

Le projet compare une **baseline simple** à **quatre modèles avancés**, chacun avec ses intervalles :

| Famille | Modèles | Intervalles |
|---|---|---|
| Baselines | médiane globale ; régression quantile linéaire | brut, CQR, CQR Mondrian |
| Arbres | LightGBM (quantiles 0,05 à 0,95), Quantile Regression Forest | brut, split conformal, CQR, CQR Mondrian |
| Distributions | NGBoost (loi log-normale) | brut, CQR, CQR Mondrian |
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

Python 3.11 ou plus récent.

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
├── tests/                     pytest : 22 tests (conformal, métriques, données, modèles, fuite, déploiement)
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
python -m pytest -q                          # 22 tests

# Synthétique (Ikram et Salma)
python main.py preparer  --jeu synth
python verif_mapie.py
python main.py entrainer --jeu synth_hetero --reglage
python main.py ikram     --jeu synth_hetero
python main.py baseline  --jeu synth_hetero
python main.py conformel --jeu synth_hetero

# Réel (Mohammed, Salma, Ikram)
python main.py preparer  --jeu reel
python main.py entrainer --jeu reel --reglage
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
  utilisés. Les tableaux de ce README utilisent les réglages par défaut.
- `ikram`, `baseline` : pas de réglage, entraînement sur le train seulement.
- Les graines sont fixées à 42. NGBoost et le réseau peuvent varier légèrement d'une machine à l'autre.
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

## Résultats

### Jeu réel, avec contrôle des ex æquo (`--jitter`), test de 14 304 séjours

Couverture, largeur (en jours) et interval score sur le test. La baseline linéaire est en tête de liste
pour la comparaison.

| Modèle | Niveau | Méthode | Couverture | Largeur | Interval score |
|---|---|---|---|---|---|
| Baseline médiane | 80 % | CQR | 0,800 | 7,57 | 10,09 |
| Baseline linéaire | 80 % | CQR | 0,796 | 7,16 | 9,73 |
| LightGBM | 80 % | brut | 0,786 | 6,95 | 9,66 |
| LightGBM | 80 % | CQR | 0,797 | 7,07 | 9,65 |
| LightGBM | 80 % | split | 0,803 | 6,01 | 10,53 |
| QRF | 80 % | CQR | 0,802 | 7,22 | 9,71 |
| NGBoost | 80 % | CQR | 0,798 | 7,22 | 9,69 |
| Réseau | 80 % | CQR | 0,800 | 7,17 | 9,80 |
| Baseline médiane | 90 % | CQR | 0,896 | 9,91 | 11,61 |
| Baseline linéaire | 90 % | CQR | 0,899 | 9,42 | 11,26 |
| LightGBM | 90 % | CQR | 0,897 | 9,22 | 11,19 |
| QRF | 90 % | brut | 0,901 | 9,46 | 11,27 |
| NGBoost | 90 % | CQR | 0,900 | 9,90 | 11,36 |
| Réseau | 90 % | CQR | 0,896 | 9,18 | 11,44 |

**Lecture honnête.**
- Toutes les méthodes CQR tiennent leur cible à ±0,01 près, y compris les baselines.
- La **baseline médiane** est nettement moins bonne (interval score 10,09 à 80 % contre 9,65 pour LightGBM).
  Elle sert de repère : elle montre ce que rapporte d'utiliser les variables.
- La **baseline linéaire** est très proche des modèles avancés : 9,73 contre 9,65 à 80 %, et 11,26 contre 11,19
  à 90 % pour LightGBM. Sur ce jeu, les modèles avancés n'apportent pas de gain net sur le score d'intervalle.
  Leur intérêt tient surtout aux intervalles adaptatifs, qui s'élargissent pour les séjours incertains.
- Le **split conformal** (LightGBM) donne les intervalles les plus étroits à 80 % (6,0 jours) avec une couverture
  proche de la cible, mais il utilise la même demi-largeur pour tous les patients, alors que le CQR s'adapte.
  Son interval score est plus mauvais (10,53 contre 9,65).

### Jeu réel, sans jitter (référence)

Sans jitter, LightGBM brut et CQR donnent les mêmes bornes à 80 % (couverture 0,871 pour les deux) : c'est l'effet
des ex æquo. Les autres modèles sont proches : NGBoost CQR 0,801 (largeur 7,22), réseau CQR 0,799 (7,15), QRF
0,901 (7,21), régression linéaire CQR 0,796 (7,30). Fichiers : `results/tableau_conforme.csv`.

### Pinball (jeu réel, sans jitter, test)

| Modèle | q05 | q10 | q50 | q90 | q95 |
|---|---|---|---|---|---|
| LightGBM | 0,165 | 0,327 | 1,066 | 0,626 | 0,379 |
| QRF | 0,165 | 0,325 | 1,068 | 0,627 | 0,381 |
| NGBoost | 0,173 | 0,336 | 1,072 | 0,628 | 0,385 |
| Réseau | 0,168 | 0,329 | 1,077 | 0,637 | 0,392 |

### Jeu synthétique `synth_hetero` (vraie loi connue)

Couverture à 80 % pour les méthodes CQR : LightGBM 0,798, réseau 0,799, NGBoost 0,792, QRF 0,795.
MAE entre quantile prédit et vrai quantile (médiane) : réseau 0,074, NGBoost 0,098, QRF 0,122, LightGBM 0,141.
Le réseau et NGBoost se rapprochent le mieux de la vraie loi, qui est log-normale.

Les tableaux complets sont dans `results/` (`tableau_conforme.csv`, `tableau_pinball.csv`,
`couverture_groupes.csv`), `results/reel_jitter/` pour le jitter, `results/synth_hetero/` pour le synthétique.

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

- Le modèle déployé est LightGBM entraîné sur le train. Les constantes CQR (Q) viennent de la calibration
  (avec le jitter : 0,057 à 80 %, 0,031 à 90 %). Le test n'intervient pas.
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
- **Salma SAMADI** : LightGBM, QRF, split conformal, CQR et CQR Mondrian (`src/conformal.py`), README initial.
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
- NGBoost et le réseau ne sont pas réglés. Un réglage par validation croisée groupée sur le train pourrait
  changer le classement.
