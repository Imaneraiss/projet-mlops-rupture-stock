# Matrice de traçabilité — Exigence → Preuve

| # | Exigence (mission) | Fichier / commande / résultat / capture |
|---|---|---|
| 1 | Dépôt Git reproductible (README, arbo, install, commande unique) | `README.md`, `params.yaml`, `pipeline.py` |
| 2 | Chaîne données documentée (sources, schéma, params, métriques, artefacts, empreintes) | `schemas/features.json`, `params.yaml`, `evidence/last_run.json`, `train_sha256` / `test_sha256` dans `evidence/decisions/*.json` |
| 3 | Contrôles qualité automatisés + quality gate + décision acceptation/rejet | `src/training/data_quality.py`, `src/training/gate.py`, `evidence/data_quality_report.json`, `evidence/decisions/gate_nominal_*.json`, `gate_echec_donnees_*.json`, `gate_nominal_v2_*.json`, `pytest tests/test_data_quality.py` (9/9), `pytest tests/test_gate_and_promotion.py` (5/5) |
| 4 | Service de prédiction (API, tests, registre, packaging, CI, stratégie de mise en prod) | **Périmètre B** : `src/serving/` — non couvert par A. Registre : MLflow Registry `stockout-risk-classifier`, alias `champion=v1` |
| 5 | Observabilité (métriques service + modèle, scénarios stable/dégradé, seuils, décisions) | Volet modèle : `src/monitoring/drift.py`, `reports/reference_stats.json`, `evidence/drift_{test,promo,saison}.json`, `params.yaml → drift`, `pytest tests/test_drift.py` (3/3) |
| 6 | Boucle de vie (feedback exploitable, action de suivi, promotion, rollback/non-promotion) | `src/training/feedback.py`, `src/training/promote.py`, `evidence/decisions/feedback_*.json` (RETRAIN), `promote_*.json` (NON-PROMOTION), `rollback_*.json` (no-op), `data/processed/train_augmented.csv` |
| 7 | Rapport final + dossier de preuves (traçabilité exigence → preuve) | `reports/RAPPORT_FINAL.md`, `reports/MATRICE_TRACABILITE.md`, `evidence/` |
| Compétence | Traduire besoin métier → objectif ML, critères, contraintes, risques | `RAPPORT_FINAL.md §1–2`, `params.yaml` (seuils, contraintes) |
| Compétence | Chaîne reproductible (données, code, params, métriques, artefacts, empreintes) | `pipeline.py`, `evidence/last_run.json` (`train_sha256`), `evidence/decisions/*.json` (`git_commit`) |
| Compétence | Décision d'acceptation/rejet explicable | `evidence/decisions/gate_*.json`, `evidence/decisions.md` |
| Compétence | Enregistrer, servir, versionner, faire évoluer | MLflow Registry + aliases (`champion`), `promote.py`, `feedback.py` |
| Compétence | Détecter dérive et transformer signaux en décisions | `drift.py` + seuils PSI + règles dans `decisions.md` |
| Compétence | Feedback, réversibilité, amélioration continue | `feedback.py` (RETRAIN), `promote.py --rollback`, `train_augmented.csv` |
| Compétence | Communiquer résultats vérifiables | ce rapport + matrice + `evidence/` |