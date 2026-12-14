# Durée de séjour hospitalier : intervalles de prédiction calibrés

Projet de Machine Learning, EMI 2026.
Équipe : Mohammed BENLAMINE, Salma SAMADI, Ikram MOUDNIBI.
Encadrant : Prof. Y. Lamrani Alaoui.

## Objectif

Prédire la **durée de séjour hospitalier** (`time_in_hospital`, en jours, de 1 à 14) d'un patient diabétique
à partir des informations connues à l'admission, et fournir un **intervalle de prédiction calibré** :
pour une cible de 80 % ou 90 %, l'intervalle doit contenir la vraie durée dans la proportion annoncée,
sans hypothèse forte sur la loi des erreurs.

Trois familles de modèles sont comparées, chacune avec ses intervalles :

| Famille | Modèles | Intervalles |
|---|---|---|
| Arbres | LightGBM (quantiles 0,05 à 0,95), Quantile Regression Forest | brut, split conformal, CQR, CQR Mondrian |
| Distributions | NGBoost (loi log-normale) | brut, CQR, CQR Mondrian |
| Réseau | Réseau multi-quantiles (numpy) | brut, CQR, CQR Mondrian |

Les jeux **synthétiques** (trois scénarios) servent à contrôler les méthodes quand la vraie loi est connue.

## Données

Jeu **« Diabetes 130-US Hospitals for Years 1999-2008 »** (UCI, id 296, licence CC BY 4.0).

1. Ouvrir la page : https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
2. Cliquer sur **Download** (fichier `diabetes+130-us+hospitals+for+years+1999-2008.zip`).
3. Extraire `diabetic_data.csv` et le placer dans **`data/raw/diabetic_data.csv`**.

Le fichier fait 101 766 lignes (séjours) et 50 colonnes. Il n'est pas versionné dans le dépôt (`data/` est ignoré).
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
├── main.py                  point d'entrée : preparer, entrainer, ikram, conformel, shap
├── verif_mapie.py           contrôle : notre CQR donne les mêmes bornes que MAPIE
├── README.md
├── requirements.txt
├── CHANGEMENTS.md           historique des modifications de l'équipe
├── src/
│   ├── config.py            constantes : graine, quantiles, niveaux, features, variables interdites
│   ├── data.py              préparation du jeu réel UCI (Mohammed)
│   ├── synthetic.py         jeux synthétiques, trois scénarios (Ikram)
│   ├── metrics.py           pinball, couverture, largeur, interval score, MAE (Mohammed)
│   ├── conformal.py         split conformal, CQR, CQR Mondrian (Salma)
│   ├── io_utils.py          lecture des splits, écriture et contrôle des prédictions
│   └── models/
│       ├── lgbm_quantile.py LightGBM quantiles (Salma)
│       ├── qrf.py           Quantile Regression Forest (Salma)
│       ├── ngboost_model.py NGBoost log-normal (Ikram)
│       ├── mlp_quantiles.py réseau multi-quantiles, numpy (Ikram)
│       └── encodage.py      one-hot des catégories, commun aux modèles d'Ikram
├── tests/                   pytest : conformal, metrics, data, ngboost, mlp
├── notebooks/               exploration de Salma (arbres, conformel)
├── data/
│   ├── raw/                 diabetic_data.csv (à placer, non versionné)
│   └── splits/              train, calib, test (générés par preparer)
└── results/                 prédictions, intervalles, tableaux (générés)
```

## Découpage des données

- **Par patient** : tous les séjours d'un même `patient_nbr` sont dans la même partie.
- Train environ 60 %, calibration et test environ 20 % chacun (par patients). Graine **42**.
- Calibration et test : **un seul séjour par patient**, tiré au hasard. Cela évite qu'un patient
  fréquent pèse plusieurs fois.
- Le test ne sert à **aucun réglage**, la calibration non plus. Le réglage (LightGBM, QRF) se fait par
  validation croisée groupée par patient, sur le train uniquement.
- Variables utilisées (connues à l'admission, scénario A) : `race`, `gender`, `age`, `admission_type_id`,
  `admission_source_id`, `payer_code`, `medical_specialty`, `number_outpatient`, `number_emergency`,
  `number_inpatient`. Les variables observées après l'admission (laboratoire, médicaments, diagnostics,
  destination à la sortie) sont **exclues** ; `io_utils.features` lève une erreur si elles apparaissent.

## Reproduire les résultats

Depuis le dossier `projet-ml` :

```bash
python -m pytest -q

# Partie synthétique (Ikram et Salma)
python main.py preparer  --jeu synth
python verif_mapie.py
python main.py entrainer --jeu synth_hetero --reglage
python main.py conformel --jeu synth_hetero
python main.py ikram     --jeu synth_hetero
python main.py conformel --jeu synth_hetero

# Partie réelle (Mohammed, Salma, Ikram)
python main.py preparer  --jeu reel
python main.py entrainer --jeu reel --reglage
python main.py ikram     --jeu reel
python main.py conformel --jeu reel
python main.py shap      --jeu reel

# Contrôle des ex æquo (cible entière) : bruit uniforme de -0,5 à 0,5
python main.py entrainer --jeu reel --jitter
python main.py ikram     --jeu reel --jitter
python main.py conformel --jeu reel --jitter
```

- `--reglage` lance la validation croisée groupée (LightGBM et QRF) et écrit `results/meilleurs_parametres.json`.
  Sans cette option, ces paramètres sont rechargés depuis ce fichier.
- `ikram` n'a pas de réglage : réglages fixes, entraînement sur le train seulement.
- Les graines sont fixées à 42, mais NGBoost et le réseau peuvent varier légèrement d'une machine à l'autre.

## Méthodes

- **Split conformal** (LightGBM seulement) : intervalle `q50 ± Q`, Q est le quantile conforme des
  erreurs absolues sur la calibration.
- **CQR** (Romano et al., 2019) : intervalle `[q_bas(x) - Q ; q_haut(x) + Q]`, Q calé sur les scores
  `max(q_bas - y, y - q_haut)` de la calibration. Garantie de couverture marginale.
- **CQR Mondrian** : un Q par groupe (tranche d'âge, ou type d'admission). Un groupe de moins de 100
  patients en calibration reprend le Q global.
- **Bornes physiques** : la cible réelle est entière, entre 1 et 14 jours. Les bornes sont ramenées dans
  `[1 ; 14]` (`config.bornes`). Pour le jitter, elles deviennent `[0,5 ; 14,5]`.
- **Ex æquo** : la cible est un entier, donc beaucoup de scores valent exactement 0. Sans contrôle, le
  CQR peut donner exactement les mêmes bornes que le brut. `--jitter` ajoute un bruit uniforme pour
  lever les ex æquo. Les tableaux du jitter sont la référence à présenter.
- **Contrôle MAPIE** : `verif_mapie.py` vérifie que notre CQR donne les mêmes bornes que
  `mapie.ConformalizedQuantileRegressor` (écart < 1e-6 jour).

## Métriques

Calculées dans `src/metrics.py` :

- **Couverture** : part des `y` dans `[lo ; hi]`. Cible 0,80 ou 0,90.
- **Largeur moyenne** : `mean(hi - lo)`, en jours. Plus petit est mieux à couverture égale.
- **Pinball** : perte des quantiles, par quantile, pour LightGBM, QRF, NGBoost et le réseau.
- **Interval score** (Winkler) : largeur + pénalité `2/α` × distance des observations manquées.
- **MAE** : erreur absolue entre quantile prédit et vrai quantile (synthétique seulement).
- **Couverture par groupe** : couverture et largeur par tranche d'âge et par type d'admission
  (`results/couverture_groupes.csv`).

## Résultats

### Jeu réel, avec contrôle des ex æquo (`--jitter`), test de 14 304 séjours

Couverture et largeur (en jours) sur le test, méthodes CQR et brut.

| Modèle | Niveau | Méthode | Couverture | Largeur | Interval score |
|---|---|---|---|---|---|
| LightGBM | 80 % | brut | 0,786 | 6,95 | 9,66 |
| LightGBM | 80 % | CQR | 0,797 | 7,07 | 9,65 |
| LightGBM | 80 % | split | 0,803 | 6,01 | 10,53 |
| QRF | 80 % | CQR | 0,802 | 7,22 | 9,71 |
| NGBoost | 80 % | CQR | 0,798 | 7,22 | 9,69 |
| Réseau | 80 % | CQR | 0,800 | 7,17 | 9,80 |
| LightGBM | 90 % | CQR | 0,897 | 9,22 | 11,19 |
| QRF | 90 % | brut | 0,901 | 9,46 | 11,27 |
| NGBoost | 90 % | CQR | 0,900 | 9,90 | 11,36 |
| Réseau | 90 % | CQR | 0,896 | 9,18 | 11,44 |

Lecture : avec le jitter, toutes les méthodes CQR tiennent leur cible à ±0,01 près. Le split conformal
(LightGBM) donne les intervalles les plus étroits (6,0 jours à 80 %, 7,9 à 90 %) avec une couverture proche de
la cible, mais il utilise la même demi-largeur pour tous les patients, alors que le CQR s'adapte à chaque
séjour. Son interval score est aussi plus mauvais (10,53 contre 9,65 à 80 %). Les écarts de largeur entre
modèles CQR restent modestes (7,0 à 7,2 jours à 80 %).

### Jeu réel, sans jitter (référence)

Sans jitter, LightGBM brut et CQR donnent les mêmes bornes à 80 % (0,871 pour les deux) : c'est l'effet
des ex æquo décrit plus haut. Les autres modèles sont proches : NGBoost CQR 0,801 (largeur 7,22), réseau
CQR 0,799 (7,15), QRF 0,901 (7,21). Les fichiers sont dans `results/tableau_conforme.csv`.

### Pinball (jeu réel, sans jitter, test)

| Modèle | q05 | q10 | q50 | q90 | q95 |
|---|---|---|---|---|---|
| LightGBM | 0,165 | 0,327 | 1,066 | 0,626 | 0,379 |
| QRF | 0,165 | 0,325 | 1,068 | 0,627 | 0,381 |
| NGBoost | 0,173 | 0,336 | 1,072 | 0,628 | 0,385 |
| Réseau | 0,168 | 0,329 | 1,077 | 0,637 | 0,392 |

### Jeu synthétique `synth_hetero` (vraie loi connue)

Couverture à 80 % pour les méthodes CQR : LightGBM 0,798, réseau 0,799, NGBoost 0,792, QRF 0,795.
MAE entre quantile prédit et vrai quantile (médiane) : réseau 0,074, NGBoost 0,098, QRF 0,122,
LightGBM 0,141. Le réseau et NGBoost se rapprochent le mieux de la vraie loi.

Les tableaux complets sont dans `results/` (`tableau_conforme.csv`, `tableau_pinball.csv`,
`couverture_groupes.csv`, `reel_jitter/` pour le jitter, `synth_hetero/` pour le synthétique).

## Format d'échange (contrat commun)

- `results/predictions/<modele>_<calib|test>.csv` : colonnes `encounter_id, y, q05, q10, q50, q90, q95`.
  Modèles : `lgbm`, `qrf`, `ngboost`, `mlp`.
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

- Le jeu est un extrait de 1999-2008 dans 130 hôpitaux américains. La généralisation à un autre contexte
  n'est pas testée.
- La garantie de couverture de la CQR est **marginale** : elle tient en moyenne, pas pour chaque patient.
  Les couvertures par groupe (`couverture_groupes.csv`) montrent des écarts, surtout pour les 80 ans et
  plus.
- Les variables sont celles connues à l'admission (scénario A). Les variables de laboratoire ou de
  médicaments donneraient de meilleures prédictions, mais seraient connues trop tard.
- Le réseau multi-quantiles est écrit en numpy pur (PyTorch n'était pas disponible dans
  l'environnement de travail). Ses réglages sont fixes, sans recherche d'hyperparamètres.
