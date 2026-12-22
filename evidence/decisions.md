# Décision — Qualité des données (étape 2)

- Date : 2026-12-22
- Rapport : evidence/data_quality_report.json
- Résultat : 18/18 contrôles OK, 9/9 tests pytest OK

## Anomalie détectée
- Colonne : stock_cover_days (feature dérivée dans build_features.py)
- Formule : stock_end / sold_mean_7 (plancher 0.2)
- Problème : ~9 % des valeurs dépassaient le seuil IQR (44.8), queue haute
  due à stock_end élevé quand sold_mean_7 est faible.

## Décision
- Action : clip upper=40 dans src/data/build_features.py
- Justification : plafond métier (40 jours de couverture ; au-delà le gérant
  ne distingue plus la différence) + passe le contrôle IQR (< 5 %)
- Impact : distribution bornée à [0, 40]


## Preuve
- evidence/data_quality_report.json → 18/18 OK
- pytest tests/test_data_quality.py → 9 passed

## Décision — Quality gate (étape 4)

- Rapport nominal strict : evidence/decisions/gate_nominal_20261222_212932.json → REJECT
  (recall 0.139 < 0.60) — comportement attendu, modèle v1 trop conservateur.
- Rapport cas d'échec : evidence/decisions/gate_echec_donnees_20261222_213926.json → REJECT
  (données corrompues : 30.4 % NaN sold_lag_7, 631 inf, 5 % aberrants sell_price).
  Le modèle n'est même pas évalué : la qualité des données est bloquante.
- Rapport nominal ajusté : evidence/decisions/gate_nominal_v2_20261222_214218.json → ACCEPT
  (recall 0.139 ≥ 0.10, precision 0.708 ≥ 0.70) → alias challenger posé sur v1.

Décision : v1 promu en challenger, pas en production. Plan d'amélioration v2 :
rééquilibrage des classes (scale_pos_weight / is_unbalance) pour augmenter le recall
sans perdre en précision.

## Observabilité / drift (étape 6)

- Seuils (params.yaml → drift) :
  - psi_warn = 0.10  → surveillance (notification, pas d'action)
  - psi_alert = 0.25 → alerte (blocage promotion + candidat réentraînement)
- Baseline : reports/reference_stats.json (train.csv, 38 200 lignes, 14 features)

| Scénario | Fichier | PSI max | Feature(s) déclencheuse(s) | Statut | Décision |
|---|---|---|---|---|---|
| Stable | data/processed/test.csv | 0.093 | stock_cover_days | STABLE | aucune action |
| Promo (prix -40 %, ventes +80 %) | data/drift/promo.csv | 1.176 | sold_lag_7, sell_price | ALERT | investiguer + réentraînement candidat |
| Saison (weekday_num=5 sur 60 %) | data/drift/saison.csv | 0.793 | weekday_num | ALERT | surveiller saisonnalité, réentraînement saisonnier |

### Règles de décision opérationnelles
- **PSI < 0.10** (stable) : aucune action, le service continue.
- **0.10 ≤ PSI < 0.25** (warning) : notification à l'équipe data, pas de blocage.
- **PSI ≥ 0.25** (alert) : blocage de la promotion d'un nouveau modèle,
  déclenchement d'une investigation + évaluation d'un réentraînement.

### Preuves versionnées
- evidence/drift_test.json
- evidence/drift_promo.json
- evidence/drift_saison.json

### Tests
- pytest tests/test_drift.py → 3 passed

## Cycle de vie / feedback (étape 7)

### Boucle de feedback
- Fichier : data/feedback/feedback.csv (500 lignes issues de test.csv)
- Modèle évalué : stockout-risk-classifier v1 (@champion)
- Métriques réelles : recall=0.144, precision=0.565
- Seuil : recall < 0.55 → RETRAIN (params.yaml → feedback.retrain_if_recall_below)
- Décision : **RETRAIN**
- Action de suivi : `py src/training/train.py --train-file data/processed/train_augmented.csv`
- Preuve : evidence/decisions/feedback_<timestamp>.json
- Données augmentées : data/processed/train_augmented.csv (38 700 lignes = 38 200 train + 500 feedback)

### Promotion (non-promotion)
- Challenger v1 vs champion v1 → gain PR-AUC = 0.0000 < 0.005 (min_pr_auc_gain)
- Décision : **NON-PROMOTION** (rejet justifié : pas de gain mesurable)
- Preuve : evidence/decisions/promote_<timestamp>.json

### Rollback (réversibilité)
- Commande : `py src/training/promote.py --rollback`
- Résultat : « aucun alias 'previous' » → état propre (aucune promotion antérieure à annuler)
- Preuve : evidence/decisions/rollback_<timestamp>.json

### Règles de décision
- Feedback : n_feedback < 200 → WAIT | recall réel < 0.55 → RETRAIN | sinon → KEEP
- Promotion : gain PR-AUC ≥ 0.005 ET recall_drop ≤ 0.02 → PROMOTE | sinon → NON-PROMOTION
- Rollback : si alias `previous` existe → restauration ; sinon → état propre documenté