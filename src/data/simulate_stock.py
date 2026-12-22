"""Simule le stock et les réapprovisionnements au-dessus des ventes M5.

Entrée : data/processed/sales_subset.csv, params.yaml
Sortie : data/processed/stock_simulated.csv
         (ajoute : stock_end, lost_sales, stockout)

Usage (depuis la racine du dépôt) : python src/data/simulate_stock.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "data" / "processed" / "sales_subset.csv"
OUT = ROOT / "data" / "processed" / "stock_simulated.csv"


def simulate_group(demand: np.ndarray, p: dict, rng: np.random.Generator):
    """Simule un couple (magasin, produit) jour après jour."""
    n = len(demand)
    # Moyenne des ventes passées (décalée d'un jour : on ne regarde jamais le futur)
    avg = (
        pd.Series(demand).shift(1).rolling(p["avg_window_days"], min_periods=1).mean()
    ).to_numpy(copy=True)
    avg[0] = max(demand[:7].mean(), 0.2)
    avg = np.maximum(np.nan_to_num(avg, nan=0.2), 0.2)

    stock = math.ceil(p["initial_stock_days"] * avg[0])
    pending = []  # commandes en route : (jour d'arrivée, quantité)
    stock_end = np.zeros(n, dtype=int)
    lost = np.zeros(n, dtype=int)

    for t in range(n):
        # 1. Livraisons du matin
        for arrival, qty in [o for o in pending if o[0] <= t]:
            stock += qty
        pending = [o for o in pending if o[0] > t]

        # 2. Les clients achètent (ventes plafonnées par le stock disponible)
        sold = min(int(demand[t]), stock)
        lost[t] = int(demand[t]) - sold
        stock -= sold
        stock_end[t] = stock

        # 3. Commande du soir, si le stock est bas et qu'aucune commande n'est en route
        if stock <= p["reorder_point_days"] * avg[t] and not pending:
            qty = math.ceil(p["order_cover_days"] * avg[t])
            delay = p["lead_time_days"]
            if rng.random() < p["delay_prob"]:
                delay += p["extra_delay_days"]
            pending.append((t + delay, qty))

    return stock_end, lost


def main() -> None:
    p = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["simulation"]
    rng = np.random.default_rng(p["seed"])

    df = pd.read_csv(IN, parse_dates=["date"])
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    stock_end = np.zeros(len(df), dtype=int)
    lost = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby(["store_id", "item_id"]).indices.items():
        s, l = simulate_group(df.loc[idx, "sales"].to_numpy(), p, rng)
        stock_end[idx] = s
        lost[idx] = l

    df["stock_end"] = stock_end
    df["lost_sales"] = lost
    df["stockout"] = (df["stock_end"] <= p["rupture_threshold"]).astype(int)

    df.to_csv(OUT, index=False)

    rate = df["stockout"].mean()
    print(f"OK : {len(df)} lignes écrites dans {OUT}")
    print(f"Taux de rupture global : {rate:.1%}")
    print(df.groupby("store_id")["stockout"].mean().map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()