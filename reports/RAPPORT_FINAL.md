# Rapport final — Prédiction de rupture de stock

**Auteur (périmètre A)** : Imane
**Dépôt** : projet-mlops-rupture-stock
**Date** : 2026-12-22

## 1. Cas métier

Un gérant de magasin doit décider **chaque soir** s'il passe une commande de réassort pour
éviter une rupture de stock dans les **3 prochains jours**. La décision prédictive est :
**« ce produit sera-t-il en rupture dans les 3 jours ? »** (cible binaire `target`).
Bénéficiaire : le gérant (processus de réassort quotidien).

## 2. Données

- Source : dataset simulé `stock_simulated.csv` (stock + ventes + ruptures), dérivé de
  `sales_train_evaluation.csv`, `sell_prices.csv`, `calendar.csv`.
- 14 features (stock, ventes passées, prix, calendrier).
- Split chronologique : train `2014-12-27 → 2016-01-12` (38 200 lignes),
  test `2016-01-16 → 2016-05-19` (12 500 lignes), **trou de 3 jours** entre les deux
  pour éviter la fuite (cf. `tests/test_no_leakage.py`).
- Part de ruptures : ~15.7 % train / ~16.3 % test.

## 3. Modélisation

- Deux modèles comparés via MLflow : régression logistique (recall=0.729, precision=0.293,
  PR-AUC=0.372) et LightGBM (recall=0.139, precision=0.708, PR-AUC=0.458).
- Meilleur PR-AUC → **LightGBM**, enregistré comme `stockout-risk-classifier` **v1**
  dans le MLflow Model Registry.

## 4. Qualité des données (étape 2)

- `src/training/data_quality.py` : 18 contrôles (schéma, manquants, infinis, négatifs,
  cible binaire, aberrants, split chronologique).
- Anomalie détectée : `stock_cover_days` ~9 % au-dessus du seuil IQR → décision de
  **clip upper=40** dans `build_features.py` (plafond métier).
- Résultat final : **18/18 contrôles OK**, `pytest tests/test_data_quality.py` → **9 passed**.
- Preuve : `evidence/data_quality_report.json` + `evidence/decisions.md`.

## 5. Quality gate (étape 4)

Trois décisions versionnées dans `evidence/decisions/` :

| Cas | Label | Données | Seuils | Décision | Raison |
|---|---|---|---|---|---|
| Nominal strict | nominal | valides | recall≥0.60 | REJECT | recall 0.139 < 0.60 |
| Échec | echec_donnees | corrompues | inchangés | REJECT | 30.4% NaN sold_lag_7, 631 inf, 5% aberrants |
| Nominal ajusté | nominal_v2 | valides | recall≥0.10, prec≥0.70 | ACCEPT → challenger | recall 0.139, prec 0.708 |

## 6. Observabilité (étape 6)

- Référence : `reports/reference_stats.json` (train, 14 features).
- Seuils PSI : `psi_warn=0.10`, `psi_alert=0.25`.
- Résultats :

| Scénario | PSI max | Feature déclencheuse | Statut |
|---|---|---|---|
| Stable (`test.csv`) | 0.093 | stock_cover_days | STABLE |
| Promo (`promo.csv`) | 1.176 | sold_lag_7, sell_price | ALERT |
| Saison (`saison.csv`) | 0.793 | weekday_num | ALERT |

- Preuves : `evidence/drift_test.json`, `drift_promo.json`, `drift_saison.json`.
- Tests : `pytest tests/test_drift.py` → **3 passed**.

## 7. Cycle de vie / feedback (étape 7)

- Feedback : 500 retours (`data/feedback/feedback.csv`), recall réel 0.144 < 0.55 →
  décision **RETRAIN**, action `train.py --train-file train_augmented.csv`.
- Promotion : challenger v1 vs champion v1 → gain PR-AUC = 0.0000 < 0.005 →
  **NON-PROMOTION** (rejet justifié).
- Rollback : `promote.py --rollback` → « aucun alias 'previous' » → état propre.
- Alias MLflow : `champion=v1`.
- Preuves : `evidence/decisions/feedback_*.json`, `promote_*.json`, `rollback_*.json`.

## 8. Limites et suite

- Recall faible du modèle retenu (0.139) → un réentraînement sur données augmentées
  (v2) est la prochaine action planifiée.
- Le service de prédiction (API, Docker, CI) relève du périmètre **B** (`src/serving/`).
- La promotion en production reste conditionnée à une amélioration mesurée du PR-AUC.

## 9. Reproductibilité

- Commande unique : `make all` (ou `python pipeline.py`) — voir README.
- Toutes les décisions sont journalisées dans `evidence/decisions/` avec timestamps,
  empreintes SHA256 (`test_sha256`, `train_sha256`) et `git_commit`.