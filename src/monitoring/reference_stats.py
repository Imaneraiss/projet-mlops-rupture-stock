"""Tâche 4 : statistiques de référence du jeu d'entraînement (utilisées par B pour détecter la dérive)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from common import ROOT, git_commit, load_params, load_schema, sha256, write_json


def main():
    params = load_params()
    schema = load_schema()
    path = ROOT / params["train"]["train_file"]
    df = pd.read_csv(path)
    stats = {}
    for f in schema["features"]:
        s = pd.to_numeric(df[f], errors="coerce").astype(float)
        v = s.dropna()
        inner = np.unique(np.quantile(v, np.linspace(0, 1, 11)))[1:-1]
        bins = np.concatenate([[-np.inf], inner, [np.inf]])
        counts, _ = np.histogram(v, bins=bins)
        stats[f] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
                    "missing_rate": float(s.isna().mean()),
                    "inner_edges": inner.tolist(), "bin_props": (counts / counts.sum()).tolist()}
    ref = {"train_file": params["train"]["train_file"],
           "train_sha256": sha256(path), "n_rows": int(len(df)),
           "target_rate": float(df[schema["target"]].mean()), "git_commit": git_commit(), "features": stats}
    out = write_json("reports/reference_stats.json", ref)
    print(f"Statistiques de référence : {len(stats)} features, {len(df)} lignes -> {out}")


if __name__ == "__main__":
    main()
