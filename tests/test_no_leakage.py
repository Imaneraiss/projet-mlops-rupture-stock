import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
import build_features as bf  # noqa: E402

DATA = ROOT / "data" / "processed" / "stock_simulated.csv"
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="stock_simulated.csv absent")


def test_features_do_not_use_the_future():
    df = pd.read_csv(DATA, parse_dates=["date"])
    dates = sorted(df["date"].unique())
    cutoff = dates[len(dates) // 2]

    full = bf.make_features(df)
    truncated = bf.make_features(df[df["date"] <= cutoff])

    a = full[full["date"] <= cutoff].reset_index(drop=True)
    b = truncated.reset_index(drop=True)
    pd.testing.assert_frame_equal(a[bf.FEATURES], b[bf.FEATURES])


def test_split_has_a_gap_and_no_overlap():
    horizon = PARAMS["features"]["horizon_days"]
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = bf.make_features(df)
    train, test = bf.split_by_time(df, PARAMS["split"]["test_fraction"], horizon)
    assert train["date"].max() + pd.Timedelta(days=horizon) < test["date"].min()
