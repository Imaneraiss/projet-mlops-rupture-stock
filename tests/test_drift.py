import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from monitoring.drift import compute_drift, props, psi  # noqa: E402


def make_ref(values):
    inner = np.unique(np.quantile(values, np.linspace(0, 1, 11)))[1:-1]
    return {"features": {"x": {"inner_edges": inner.tolist(), "bin_props": props(pd.Series(values), inner).tolist()}}}


def test_same_distribution_is_stable():
    r = np.random.default_rng(0)
    ref = make_ref(r.normal(0, 1, 5000))
    res = compute_drift(ref, pd.DataFrame({"x": r.normal(0, 1, 5000)}))
    assert res["overall"] == "stable"


def test_shifted_distribution_raises_alert():
    r = np.random.default_rng(0)
    ref = make_ref(r.normal(0, 1, 5000))
    res = compute_drift(ref, pd.DataFrame({"x": r.normal(2, 1, 5000)}))
    assert res["overall"] == "alert"


def test_psi_is_zero_for_identical_props():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
