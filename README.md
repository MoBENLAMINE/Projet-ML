# Durée de séjour hospitalier : intervalles de prédiction calibrés
Projet Machine Learning, EMI 2026. Équipe : Mohammed Benlamine, Salma Samadi, Ikram Moudnibi.
Encadrant : Prof. Y. Lamrani Alaoui.

## Installation (Python 3.11 ou plus récent)
    python -m venv .venv
    .venv\Scripts\activate          (Windows)     ou     source .venv/bin/activate   (macOS, Linux)
    pip install -r requirements.txt

## Données
Télécharger le jeu UCI « Diabetes 130-US Hospitals for Years 1999-2008 » (id 296, CC BY 4.0) et placer
`diabetic_data.csv` dans `data/raw/`. Les données ne sont pas versionnées.

## Reproduire la partie arbres et conformel
    python -m pytest -q
    python main.py preparer  --jeu synth
    python verif_mapie.py
    python main.py entrainer --jeu synth_hetero --reglage
    python main.py conformel --jeu synth_hetero
    python main.py preparer  --jeu reel
    python main.py entrainer --jeu reel --reglage
    python main.py conformel --jeu reel
    python main.py shap      --jeu reel
    python main.py entrainer --jeu reel --jitter
    python main.py conformel --jeu reel --jitter

## Partie d'Ikram : NGBoost et réseau multi-quantiles
    python main.py ikram     --jeu synth_hetero
    python main.py conformel --jeu synth_hetero
    python main.py ikram     --jeu reel
    python main.py conformel --jeu reel
    python main.py ikram     --jeu reel --jitter
    python main.py conformel --jeu reel --jitter

- `ikram` écrit `results/.../predictions/ngboost_*.csv` et `mlp_*.csv` au même format que LightGBM et QRF.
- NGBoost : loi log-normale. Réseau : numpy pur, quantiles non croisés par construction.
- Réglages fixes, entraînement sur le train seulement. Aucun réglage sur calibration ni test.
- Les jeux synthétiques sont dans `src/synthetic.py`, le jeu réel dans `src/data.py`.

Scénarios synthétiques : synth_constante, synth_hetero, synth_bornee. Graine : 42.

## Format d'échange
- `results/predictions/<modele>_<calib|test>.csv` : encounter_id, y, q05, q10, q50, q90, q95
- `results/intervalles/<modele>__<methode>_test.csv` : encounter_id, y, lo80, hi80, lo90, hi90
  (méthodes : brut, split, cqr, mondrian_age, mondrian_admission)
- Les résultats synthétiques sont dans `results/<scenario>/`.

## Règles
Le test ne sert à aucun réglage, la calibration non plus. Réglage par validation croisée groupée
par patient sur l'entraînement uniquement.
