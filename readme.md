# Prédiction de rupture de stock en point de vente

Projet d'évaluation MLOps : mettre en production un modèle traçable.

**Binôme** : Raiss Imane (données, modèle, qualité, cycle de vie) · Baddou Rim (serving, CI, observabilité)

---

## Problème métier

Chaque soir, pour chaque couple (produit, magasin) d'un supermarché, prédire s'il y aura une **rupture de stock dans les 3 prochains jours**, afin que le responsable réapprovisionnement déclenche une commande urgente avant que le rayon soit vide.

- **Utilisateur** : responsable réapprovisionnement
- **Cible** : binaire `target` = 1 si rupture dans les 3 jours suivants
- **Critère de succès** : recall élevé sur la classe « rupture », précision minimale pour limiter les fausses alertes
- **Données** : ventes réelles (sous-ensemble M5 Walmart) + stock et réapprovisionnements **simulés** (`params.yaml → simulation`)

---

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| `data/raw/` | Données sources téléchargées (non versionnées) |
| `data/processed/` | Données transformées : `train.csv`, `test.csv`, `stock_simulated.csv`, `sales_subset.csv` |
| `data/drift/` | Jeux de données dégradés injectés (`promo.csv`, `saison.csv`, `corrupt.csv`) |
| `data/feedback/` | Retours étiquetés (`feedback.csv`) |
| `src/data/` | `make_subset.py`, `simulate_stock.py`, `build_features.py` |
| `src/training/` | `make_schema.py`, `data_quality.py`, `train.py`, `gate.py`, `feedback.py`, `promote.py` |
| `src/monitoring/` | `reference_stats.py`, `drift.py`, `inject_drift.py` |
| `src/serving/` | API de prédiction *(périmètre B)* |
| `tests/` | `test_no_leakage.py`, `test_data_quality.py`, `test_drift.py`, `test_gate_and_promotion.py` |
| `reports/` | `RAPPORT_FINAL.md`, `MATRICE_TRACABILITE.md`, `reference_stats.json` |
| `evidence/` | Preuves versionnées : `data_quality_report.json`, `last_run.json`, `decisions.md`, `drift_*.json` |
| `evidence/decisions/` | Journaux de décisions horodatés (gate, feedback, promotion, rollback) |
| `schemas/` | `features.json` — contrat des 14 features |
| `docs/` | Cadrage, dictionnaire de données, rapport final |

---

## Installation

```bash
git clone <url-du-depot>
cd projet-mlops-rupture-stock
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt


## Lancer la chaine 
# 1. Données (une seule fois)
python src/data/make_subset.py
python src/data/simulate_stock.py
python src/data/build_features.py

# 2. Schéma + contrôles qualité
python src/training/make_schema.py
python src/training/data_quality.py

# 3. Entraînement (MLflow registry v1)
python src/training/train.py

# 4. Quality gate (nominal, échec, ajusté)
python src/training/gate.py --label nominal
python src/monitoring/inject_drift.py --scenario corrupt
python src/training/gate.py --test-file data/drift/corrupt.csv --label echec_donnees
python src/training/gate.py --label nominal_v2

# 5. Observabilité (dérive)
python src/monitoring/reference_stats.py
python src/monitoring/inject_drift.py --scenario promo
python src/monitoring/inject_drift.py --scenario saison
python src/monitoring/drift.py --file data/processed/test.csv
python src/monitoring/drift.py --file data/drift/promo.csv
python src/monitoring/drift.py --file data/drift/saison.csv

# 6. Cycle de vie (feedback + promotion + rollback)
python src/training/feedback.py
python src/training/promote.py
python src/training/promote.py --rollback

## Tests
pytest tests/test_no_leakage.py -v            # 2 passed
pytest tests/test_data_quality.py -v          # 9 passed
pytest tests/test_drift.py -v                 # 3 passed
pytest tests/test_gate_and_promotion.py -v    # 5 passed