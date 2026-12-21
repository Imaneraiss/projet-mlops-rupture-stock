# Prédiction de rupture de stock en point de vente

Projet d'évaluation MLOps : mettre en production un modèle traçable.
Binôme : <Raiss Imane> (données, modèle, qualité, cycle de vie) et <Baddou Rim> (serving, CI, observabilité).

## Problème métier

Chaque soir, pour chaque couple (produit, magasin) d'un supermarché, prédire s'il y aura une rupture de stock dans les 3 prochains jours, afin que le responsable réapprovisionnement déclenche une commande urgente avant que le rayon soit vide.

- Utilisateur : responsable réapprovisionnement
- Critère de succès : recall élevé sur la classe « rupture », avec une précision minimale pour limiter les fausses alertes
- Données : ventes réelles (sous-ensemble de M5 Walmart) + stock et réapprovisionnements **simulés**

## Structure du dépôt

| Dossier | Contenu |
|---|---|
| `data/raw/` | Données sources téléchargées (non versionnées) |
| `data/processed/` | Données transformées |
| `src/data/` | Sous-ensemble, simulation du stock, features |
| `src/training/` | Entraînement, évaluation, quality gate |
| `src/serving/` | API de prédiction |
| `src/monitoring/` | Métriques et détection de dérive |
| `tests/` | Tests des données, du modèle et de l'API |
| `reports/` | Rapports de validation et décisions d'acceptation |
| `evidence/` | Dossier de preuves (captures, journaux) |
| `docs/` | Cadrage, dictionnaire de données, rapport final |

## Installation

```bash
git clone <url-du-depot>
cd projet-mlops-rupture-stock
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer la chaîne complète

```bash
# Commande unique : à compléter quand la chaîne sera en place
```

## Limites et parties simulées

- Le stock et les réapprovisionnements sont simulés (paramètres dans `params.yaml`) : M5 ne contient que les ventes.
- Sous-ensemble volontairement réduit pour entraîner en quelques minutes.

## Preuves

Le tableau reliant chaque exigence du sujet à un fichier, une commande ou une capture est dans `docs/`.