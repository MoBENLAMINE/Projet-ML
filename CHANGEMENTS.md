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
