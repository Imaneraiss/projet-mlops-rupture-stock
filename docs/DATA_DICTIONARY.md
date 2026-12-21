# Dictionnaire de données

Source : M5 Forecasting (Walmart), sous-ensemble construit par `src/data/make_subset.py`.
Granularité : une ligne = un jour × un produit × un magasin.
Fichier : `data/processed/sales_subset.csv`

| Colonne | Type | Description |
|---|---|---|
| date | date (AAAA-MM-JJ) | Jour d'observation |
| store_id | texte | Identifiant du magasin (ex. CA_1) |
| item_id | texte | Identifiant du produit (catégorie FOODS) |
| sales | entier | Nombre d'unités vendues ce jour-là |
| sell_price | décimal | Prix de vente unitaire (en dollars) pour la semaine de ce jour |
| weekday | texte | Jour de la semaine |
| month | entier (1-12) | Mois |
| year | entier | Année |
| event_name_1 | texte | Événement ou jour férié du jour, « none » sinon |
| event_type_1 | texte | Type d'événement (Religious, National, Sporting, Cultural), « none » sinon |
| snap | entier (0/1) | 1 si le jour donne droit aux aides alimentaires SNAP dans l'état |

## Limites connues
- M5 ne contient que les ventes : le stock et les réapprovisionnements sont **simulés** (voir `params.yaml`, étape suivante).
- Un prix manquant (produit pas encore en rayon) est complété par le prix connu le plus proche dans le temps.
- Sous-ensemble volontairement réduit : 50 produits, 2 magasins, 540 derniers jours.