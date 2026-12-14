# Changements (version de Mohammed)

- `src/data_provisoire.py` remplacé par `src/data.py` (mêmes fonctions : `preparer_reel`, `preparer_synthetique`, `synthetique`). Le jeu réel est lu depuis `data/raw/diabetic_data.csv`, découpage par patient, graine 42.
- `src/metrics_provisoire.py` remplacé par `src/metrics.py` : `pinball`, `couverture`, `largeur`, `interval_score` (alias `winkler`), `mae`, `couverture_par_groupe`. Mêmes signatures qu'avant.
- Imports mis à jour dans `main.py`, `src/models/qrf.py`, `tests/test_conformal.py` : plus de repli sur les fichiers provisoires.
- Nouveaux tests : `tests/test_metrics.py`, `tests/test_data.py`.
- Rien n'a changé dans le contrat de fichiers (`results/predictions`, `results/intervalles`) ni dans les règles du README.
- Non fait ici : données UCI réelles (téléchargement bloqué dans l'environnement) ; `src/synthetic.py` (Ikram) n'est pas inclus, `preparer_synthetique` reste dans `src/data.py` pour que `main.py` tourne.
