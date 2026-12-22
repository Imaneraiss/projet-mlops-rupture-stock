import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from training.data_quality import check_split, failures, run_checks  # noqa: E402

CFG = {"max_missing_rate": 0.01, "outlier_iqr_factor": 5, "max_outlier_share": 0.05}
SCHEMA = {"target": "y", "features": ["a", "b"], "nonneg": ["a"]}


def clean_df(n=500, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"a": r.gamma(2, 2, n), "b": r.normal(0, 1, n), "y": r.integers(0, 2, n)})


def test_clean_data_passes():
    df = clean_df()
    assert not failures(run_checks(df, SCHEMA, CFG, df, "unit"))


@pytest.mark.parametrize("mutation, expected", [
    (lambda d: d.drop(columns=["b"]), "schema_colonnes"),
    (lambda d: d.assign(a=d["a"].mask(d.index % 3 == 0)), "valeurs_manquantes"),
    (lambda d: d.assign(a=d["a"].where(d.index % 10 != 0, np.inf)), "pas_de_valeur_infinie"),
    (lambda d: d.assign(a=d["a"].where(d.index != 0, -5.0)), "pas_de_valeur_negative_interdite"),
    (lambda d: d.assign(y=d["y"].where(d.index != 0, 3)), "cible_binaire"),
    (lambda d: d.assign(b=d["b"] * 1000), "valeurs_aberrantes"),
])
def test_corrupted_data_is_detected(mutation, expected):
    ref = clean_df()
    bad = failures(run_checks(mutation(ref.copy()), SCHEMA, CFG, ref, "unit"))
    assert expected in {c["check"] for c in bad}


def test_split_must_be_chronological():
    tr = pd.DataFrame({"date": ["2016-01-01", "2016-01-10"]})
    te = pd.DataFrame({"date": ["2016-01-05", "2016-01-20"]})
    assert failures(check_split(tr, te, SCHEMA))


def test_real_data_quality():
    schema_path = ROOT / "schemas" / "features.json"
    train_path, test_path = ROOT / "data/processed/train.csv", ROOT / "data/processed/test.csv"
    if not (schema_path.exists() and train_path.exists() and test_path.exists()):
        pytest.skip("lance d'abord make_schema.py et build_features.py")
    import yaml, json
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    tr, te = pd.read_csv(train_path), pd.read_csv(test_path)
    checks = run_checks(tr, schema, params["quality"], tr, "train") + \
        run_checks(te, schema, params["quality"], tr, "test") + check_split(tr, te, schema)
    assert not failures(checks), failures(checks)
