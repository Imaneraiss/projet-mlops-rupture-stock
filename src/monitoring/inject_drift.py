"""Tâche 5 : injecte une dérive (promo massive, saisonnalité) ou une corruption dans le jeu de test."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from common import ROOT, load_params


def apply(df: pd.DataFrame, actions: list, rng) -> pd.DataFrame:
    df = df.copy()
    for a in actions:
        op, col = a["op"], a.get("col")
        if col is not None and col not in df.columns:
            sys.exit(f"Colonne '{col}' absente. Colonnes disponibles : {df.columns.tolist()}")
        if op == "scale":
            df[col] = df[col] * a["value"]
        elif op == "shift":
            df[col] = df[col] + a["value"]
        elif op == "shift_mod":
            df[col] = (df[col] + a["value"]) % a["mod"]
        elif op == "set_value":
            df.loc[rng.random(len(df)) < a["share"], col] = a["value"]
        elif op == "set_nan":
            df.loc[rng.random(len(df)) < a["share"], col] = np.nan
        elif op == "set_inf":
            df.loc[rng.random(len(df)) < a["share"], col] = np.inf
        elif op == "flip_target":
            idx = rng.random(len(df)) < a["share"]
            tgt = a["col"]
            df.loc[idx, tgt] = 1 - df.loc[idx, tgt]
        else:
            sys.exit(f"Opération inconnue : {op}")
    return df


def main():
    params = load_params()
    scenarios = params["drift"]["scenarios"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=list(scenarios))
    ap.add_argument("--input", default=params["train"]["test_file"])
    args = ap.parse_args()
    rng = np.random.default_rng(params["train"]["seed"])
    out_df = apply(pd.read_csv(ROOT / args.input), scenarios[args.scenario], rng)
    out = ROOT / "data" / "drift" / f"{args.scenario}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False)
    print(f"Scénario '{args.scenario}' : {len(out_df)} lignes -> {out}")


if __name__ == "__main__":
    main()
