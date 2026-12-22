"""Détection de dérive par PSI (Population Stability Index). Réutilisable par l'API de B."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
DRIFT_EXCLUDE = {"month","sold_mean_7", "sold_mean_28"}


def psi(expected, actual, eps=1e-4) -> float:
    p = np.clip(np.asarray(expected, dtype=float), eps, None)
    q = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def props(series, inner_edges):
    v = pd.to_numeric(series, errors="coerce").astype(float).dropna().to_numpy()
    bins = np.concatenate([[-np.inf], inner_edges, [np.inf]])
    counts, _ = np.histogram(v, bins=bins)
    return counts / max(counts.sum(), 1)


def compute_drift(reference: dict, df: pd.DataFrame, warn=0.10, alert=0.25) -> dict:
    """PSI par feature. Statut : stable (<warn), warning (<alert), alert (>=alert)."""
    feats = {}
    for name, ref in reference["features"].items():
        if name in DRIFT_EXCLUDE:
            continue
        if name not in df.columns:
            feats[name] = {"psi": None, "status": "absent"}
            continue
        value = psi(ref["bin_props"], props(df[name], ref["inner_edges"]))
        status = "alert" if value >= alert else "warning" if value >= warn else "stable"
        feats[name] = {"psi": round(value, 4), "status": status}
    worst = max((f["psi"] for f in feats.values() if f["psi"] is not None), default=0.0)
    overall = "alert" if worst >= alert else "warning" if worst >= warn else "stable"
    return {"overall": overall, "max_psi": worst, "features": feats}

def main():
    from common import ROOT, load_params, write_json
    params = load_params()["drift"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--reference", default="reports/reference_stats.json")
    args = ap.parse_args()
    ref = json.loads((ROOT / args.reference).read_text(encoding="utf-8"))
    res = compute_drift(ref, pd.read_csv(ROOT / args.file), params["psi_warn"], params["psi_alert"])
    name = Path(args.file).stem
    write_json(f"evidence/drift_{name}.json", res)
    print(f"Dérive [{name}] : {res['overall'].upper()} (PSI max {res['max_psi']:.3f})")
    for f, r in sorted(res["features"].items(), key=lambda kv: -(kv[1]["psi"] or 0))[:5]:
        print(f"  {f:25s} PSI={r['psi']}  {r['status']}")


if __name__ == "__main__":
    main()
