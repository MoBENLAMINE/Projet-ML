# Changements

## Partie de Mohammed (version 2)
- `src/data_provisoire.py` remplacé par `src/data.py` : `preparer_reel`. Jeu réel lu depuis `data/raw/diabetic_data.csv`, découpage par patient, graine 42.
- `src/metrics_provisoire.py` remplacé par `src/metrics.py` : `pinball`, `couverture`, `largeur`, `interval_score` (alias `winkler`), `mae`, `couverture_par_groupe`.
- Tests `tests/test_metrics.py` et `tests/test_data.py` ajoutés.

## Partie d'Ikram (version 3)
- `src/synthetic.py` (nouveau) : `synthetique` et `preparer_synthetique` déplacés depuis `src/data.py`, même interface, graine 42, trois scénarios.
- `src/io_utils.py` : ajout de `ecrire_splits`, utilisé par `data.py` et `synthetic.py`.
- `src/models/encodage.py` (nouveau) : one-hot des catégories, partagé par NGBoost et le réseau.
- `src/models/ngboost_model.py` (nouveau) : NGBoost avec loi log-normale, quantiles prédits.
- `src/models/mlp_quantiles.py` (nouveau) : réseau multi-quantiles en numpy pur (PyTorch non disponible dans l'environnement), quantiles non croisés par construction.
- `main.py` : nouvelle action `ikram` (`entrainer_ikram`), qui écrit `ngboost` et `mlp` dans les prédictions.
- Tests : `tests/test_ngboost.py`, `tests/test_mlp.py` (gradient vérifié par différences finies).
- `README.md` : section « Partie d'Ikram ».

## Inchangé
- Format des prédictions et des intervalles, règles du README, `conformal.py`, `lgbm_quantile.py`, `qrf.py`.

## Consignes du cours (version 4)
- `src/baselines.py` (nouveau) : baseline médiane globale et régression quantile linéaire (statsmodels), avec `main.py baseline`. Tests dans `tests/test_baselines.py`.
- `tests/test_fuite.py` (nouveau) : vérifie que les modalités, l'encodage et la standardisation sont appris sur le train seulement.
- `notebooks/01_exploration.ipynb` (nouveau, exécuté) : analyse exploratoire, figures dans `figures/`.
- `src/interpretation.py` (nouveau) : SHAP natif LightGBM (pred_contrib) et importance par permutation, avec `main.py interpreter`. Sorties dans `results/interpretation/`.
- `src/deploiement.py` (nouveau) : artefact du modèle (LightGBM et constantes CQR calibrées sur la calibration), `predire`, avec `main.py deployer`. Artefact dans `models/modele_app.joblib`. Tests dans `tests/test_deploiement.py`.
- `app.py` (nouveau) : application Streamlit, `streamlit run app.py`.
- `requirements.txt` : ajout de `ngboost`, `statsmodels`, `streamlit`, `joblib`.
- `README.md` : réécrit (données, installation, structure, reproduction, méthodes, résultats, absence de fuite, interprétabilité, déploiement).

