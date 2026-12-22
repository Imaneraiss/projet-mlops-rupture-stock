"""Construit la cible et les features, puis fait le split temporel.

Entrée : data/processed/stock_simulated.csv, params.yaml
Sortie : data/processed/train.csv et data/processed/test.csv

Règle d'or : à la date t (le soir), on n'utilise que des infos connues à t.
Usage (depuis la racine du dépôt) : python src/data/build_features.py
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "data" / "processed" / "stock_simulated.csv"
OUT_TRAIN = ROOT / "data" / "processed" / "train.csv"
OUT_TEST = ROOT / "data" / "processed" / "test.csv"

TARGET = "target"
FEATURES = [
    "stock_end", "stock_cover_days", "stockout_today", "stockouts_last_7d",
    "sold_today", "sold_lag_1", "sold_lag_7", "sold_mean_7", "sold_mean_28",
    "sell_price", "snap", "is_event", "weekday_num", "month",
]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features du soir : n'utilisent que le passé et le jour t lui-même."""
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    g = df.groupby(["store_id", "item_id"])

    # Ce que le gérant observe vraiment : les ventes réalisées, pas la demande ratée
    df["sold_today"] = df["sales"] - df["lost_sales"]
    g = df.groupby(["store_id", "item_id"])

    df["sold_lag_1"] = g["sold_today"].shift(1)
    df["sold_lag_7"] = g["sold_today"].shift(7)
    df["sold_mean_7"] = g["sold_today"].transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["sold_mean_28"] = g["sold_today"].transform(lambda s: s.rolling(28, min_periods=28).mean())

    df["stock_cover_days"] = (df["stock_end"] / df["sold_mean_7"].clip(lower=0.2)).clip(upper=40)

    df["stockout_today"] = df["stockout"]
    df["stockouts_last_7d"] = g["stockout"].transform(lambda s: s.rolling(7, min_periods=1).sum())

    df["is_event"] = (df["event_name_1"] != "none").astype(int)
    df["weekday_num"] = df["date"].dt.dayofweek
    return df


def add_target(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """target = 1 s'il y a au moins une rupture dans les `horizon` jours suivants."""
    g = df.groupby(["store_id", "item_id"])["stockout"]
    future = pd.concat([g.shift(-k) for k in range(1, horizon + 1)], axis=1)
    # Si l'un des jours futurs est inconnu (fin des données), la cible est inconnue
    df[TARGET] = future.max(axis=1, skipna=False)
    return df


def split_by_time(df: pd.DataFrame, test_fraction: float, horizon: int):
    """Train = passé, test = futur, avec un trou de `horizon` jours entre les deux.

    Le trou évite que la cible d'un jour d'entraînement (qui regarde jusqu'à
    `horizon` jours devant) ne recouvre les jours de test.
    """
    dates = sorted(df["date"].unique())
    train_end = pd.Timestamp(dates[int(len(dates) * (1 - test_fraction)) - 1])
    test_start = train_end + pd.Timedelta(days=horizon + 1)
    train = df[df["date"] <= train_end]
    test = df[df["date"] >= test_start]
    return train, test


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    horizon = params["features"]["horizon_days"]
    test_fraction = params["split"]["test_fraction"]

    df = pd.read_csv(IN, parse_dates=["date"])
    df = make_features(df)
    df = add_target(df, horizon)
    df = df.dropna(subset=FEATURES + [TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    train, test = split_by_time(df, test_fraction, horizon)
    keep = ["date", "store_id", "item_id"] + FEATURES + [TARGET]
    train[keep].to_csv(OUT_TRAIN, index=False)
    test[keep].to_csv(OUT_TEST, index=False)

    print(f"Train : {len(train)} lignes | {train['date'].min().date()} -> {train['date'].max().date()}"
          f" | part de ruptures : {train[TARGET].mean():.1%}")
    print(f"Test  : {len(test)} lignes | {test['date'].min().date()} -> {test['date'].max().date()}"
          f" | part de ruptures : {test[TARGET].mean():.1%}")


if __name__ == "__main__":
    main()