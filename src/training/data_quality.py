"""Contrôles qualité des données (tâche 2) : schéma, manquants, infinis, négatifs, cible, aberrants, split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd


def run_checks(df: pd.DataFrame, schema: dict, cfg: dict, reference: pd.DataFrame, name: str) -> list:
    """Retourne la liste des contrôles : {dataset, check, ok, detail}."""
    checks = []

    def add(check, ok, detail=""):
        checks.append({"dataset": name, "check": check, "ok": bool(ok), "detail": str(detail)})

    feats, target = schema["features"], schema["target"]
    missing_cols = [c for c in feats + [target] if c not in df.columns]
    add("schema_colonnes", not missing_cols, f"colonnes manquantes : {missing_cols}" if missing_cols else "ok")
    if missing_cols:
        return checks
    add("non_vide", len(df) > 0, f"{len(df)} lignes")

    raw = df[feats]
    X = raw.apply(pd.to_numeric, errors="coerce")
    non_numeric = [c for c in feats if X[c].isna().sum() > raw[c].isna().sum()]
    add("types_numeriques", not non_numeric, f"non numériques : {non_numeric}" if non_numeric else "ok")

    miss = X.isna().mean()
    bad = miss[miss > cfg["max_missing_rate"]]
    add("valeurs_manquantes", bad.empty,
        {k: round(float(v), 3) for k, v in bad.items()} if not bad.empty else f"max {miss.max():.3%}")

    n_inf = int(np.isinf(X.to_numpy(dtype=float)).sum())
    add("pas_de_valeur_infinie", n_inf == 0, f"{n_inf} valeurs infinies")

    neg = [c for c in schema.get("nonneg", []) if (X[c] < 0).any()]
    add("pas_de_valeur_negative_interdite", not neg, f"négatives : {neg}" if neg else "ok")

    y = df[target]
    add("cible_binaire", bool(y.notna().all()) and set(y.dropna().unique()) <= {0, 1},
        f"valeurs : {sorted(map(str, y.dropna().unique()))[:5]}, NaN : {int(y.isna().sum())}")

    ref = reference[feats].apply(pd.to_numeric, errors="coerce")
    q1, q3 = ref.quantile(0.25), ref.quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan)
    k = cfg["outlier_iqr_factor"]
    lo, hi = q1 - k * iqr, q3 + k * iqr
    share = ((X.lt(lo, axis=1)) | (X.gt(hi, axis=1))).mean()
    bad_out = share[share > cfg["max_outlier_share"]]
    add("valeurs_aberrantes", bad_out.empty,
        {k_: round(float(v), 3) for k_, v in bad_out.items()} if not bad_out.empty else f"max {share.max():.2%}")
    return checks


def check_split(train: pd.DataFrame, test: pd.DataFrame, schema: dict) -> list:
    checks = []
    leak = schema["target"] in schema["features"]
    checks.append({"dataset": "split", "check": "cible_hors_features", "ok": not leak, "detail": "ok" if not leak else "cible dans les features"})
    if "date" in train.columns and "date" in test.columns:
        tr_max, te_min = pd.to_datetime(train["date"]).max(), pd.to_datetime(test["date"]).min()
        checks.append({"dataset": "split", "check": "test_apres_train", "ok": bool(te_min > tr_max),
                       "detail": f"fin train {tr_max.date()} / début test {te_min.date()}"})
    return checks


def failures(checks: list) -> list:
    return [c for c in checks if not c["ok"]]


def main():
    from common import ROOT, load_params, load_schema, write_json

    params = load_params()
    schema = load_schema()
    train = pd.read_csv(ROOT / params["train"]["train_file"])
    test = pd.read_csv(ROOT / params["train"]["test_file"])
    checks = (run_checks(train, schema, params["quality"], train, "train")
              + run_checks(test, schema, params["quality"], train, "test")
              + check_split(train, test, schema))
    write_json("evidence/data_quality_report.json", checks)
    for c in checks:
        print(("OK   " if c["ok"] else "FAIL ") + f"{c['dataset']:6s} {c['check']:35s} {c['detail']}")
    bad = failures(checks)
    print(f"\n{len(checks) - len(bad)}/{len(checks)} contrôles réussis -> evidence/data_quality_report.json")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
