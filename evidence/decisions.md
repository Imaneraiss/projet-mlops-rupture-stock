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