"""Génère schemas/features.json (contrat de features partagé avec B) depuis train.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from common import ROOT, load_params, write_json


def main():
    cfg = load_params()["train"]
    df = pd.read_csv(ROOT / cfg["train_file"])
    target = cfg["target"]
    if target not in df.columns:
        sys.exit(f"Colonne cible '{target}' absente. Colonnes : {df.columns.tolist()}")
    numeric = df.select_dtypes(include=["number", "bool"]).columns
    features = [c for c in numeric if c != target and c not in cfg["id_cols"]]
    excluded = [c for c in df.columns if c not in features and c != target]
    nonneg = [c for c in features if df[c].min() >= 0]
    schema = {
        "target": target,
        "features": features,
        "nonneg": nonneg,
        "dtypes": {c: str(df[c].dtype) for c in features},
    }
    path = write_json("schemas/features.json", schema)
    print(f"{len(features)} features écrites dans {path}")
    print("Features :", features)
    print("Colonnes exclues (identifiants, texte, dates) :", excluded)
    print("-> Si une colonne utile est exclue, retire-la de train.id_cols ou encode-la dans build_features.py.")


if __name__ == "__main__":
    main()