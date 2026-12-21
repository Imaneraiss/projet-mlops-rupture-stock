"""Construit un petit sous-ensemble de M5 Walmart (ventes alimentaires, Californie).

Entrées : data/raw/sales_train_evaluation.csv, calendar.csv, sell_prices.csv
Sortie  : data/processed/sales_subset.csv
          (une ligne = un jour x un produit x un magasin)

Usage (depuis la racine du dépôt) : python src/data/make_subset.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "sales_subset.csv"

# Paramètres du sous-ensemble (on les déplacera dans params.yaml à l'étape 3)
STATE = "CA"
CATEGORY = "FOODS"
STORES = ["CA_1", "CA_2"]
N_ITEMS = 50            # nombre de produits gardés
N_DAYS = 540            # derniers jours gardés (environ 1 an et demi)
MIN_TOTAL_SALES = 500   # écarte les produits quasi jamais vendus
SEED = 42               # tirage reproductible


def main() -> None:
    # 1. Ventes : on filtre d'abord, pour ne pas manipuler tout le fichier
    sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
    sales = sales[
        (sales["state_id"] == STATE)
        & (sales["cat_id"] == CATEGORY)
        & (sales["store_id"].isin(STORES))
    ].copy()

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    keep_days = day_cols[-N_DAYS:]

    # 2. Choix des produits : assez vendus, et présents dans les deux magasins
    sales["total"] = sales[keep_days].sum(axis=1)
    sold = sales[sales["total"] >= MIN_TOTAL_SALES]
    n_stores_per_item = sold.groupby("item_id")["store_id"].nunique()
    candidates = n_stores_per_item[n_stores_per_item == len(STORES)].index.to_series()

    n = min(N_ITEMS, len(candidates))
    if n < N_ITEMS:
        print(f"Attention : seulement {n} produits candidats (demandé : {N_ITEMS})")
    chosen = candidates.sample(n=n, random_state=SEED)

    subset = sales[sales["item_id"].isin(chosen)]

    # 3. Format large -> format long (une ligne par jour)
    long = subset.melt(
        id_vars=["item_id", "store_id"],
        value_vars=keep_days,
        var_name="d",
        value_name="sales",
    )

    # 4. Dates, jours fériés / événements, aide alimentaire (SNAP)
    snap_col = f"snap_{STATE}"
    calendar = pd.read_csv(
        RAW / "calendar.csv",
        usecols=["d", "date", "wm_yr_wk", "weekday", "month", "year",
                 "event_name_1", "event_type_1", snap_col],
    ).rename(columns={snap_col: "snap"})
    long = long.merge(calendar, on="d", how="left")

    # 5. Prix de vente (au niveau de la semaine)
    prices = pd.read_csv(RAW / "sell_prices.csv")
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    # 6. Nettoyage
    long["date"] = pd.to_datetime(long["date"])
    long = long.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    # Prix manquant = produit pas encore en rayon cette semaine-là : on propage
    long["sell_price"] = long.groupby(["store_id", "item_id"])["sell_price"].transform(
        lambda s: s.ffill().bfill()
    )
    long[["event_name_1", "event_type_1"]] = long[["event_name_1", "event_type_1"]].fillna("none")

    columns = ["date", "store_id", "item_id", "sales", "sell_price",
               "weekday", "month", "year", "event_name_1", "event_type_1", "snap"]
    long = long[columns]

    # 7. Contrôles rapides avant d'écrire le fichier
    expected_rows = n * len(STORES) * len(keep_days)
    assert len(long) == expected_rows, f"{len(long)} lignes au lieu de {expected_rows}"
    assert long["sales"].notna().all(), "ventes manquantes"
    assert long["sell_price"].notna().all(), "prix manquants"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT, index=False)

    print(f"OK : {len(long)} lignes écrites dans {OUT}")
    print(f"Produits : {n} | magasins : {len(STORES)} | jours : {len(keep_days)}")
    print(f"Période : {long['date'].min().date()} -> {long['date'].max().date()}")


if __name__ == "__main__":
    main()