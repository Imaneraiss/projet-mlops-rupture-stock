"""Tâche 7 : stratégie de promotion challenger -> champion, non-promotion et rollback."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from common import (MODEL_NAME, ROOT, compute_metrics, git_commit, load_params, load_schema,
                    load_xy, setup_mlflow, timestamp, write_json)


def evaluate(mlflow, uri, df, schema, thr):
    model = mlflow.sklearn.load_model(uri)
    X, y = load_xy(df, schema)
    return compute_metrics(y, model.predict_proba(X)[:, 1], thr)


def alias_version(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias).version
    except Exception:
        return None


def promotion_rule(ch, champ, cfg):
    """Retourne (promouvoir?, raisons). champ=None -> premier modèle."""
    if champ is None:
        return True, ["aucun champion : premier modèle accepté par la quality gate"]
    reasons = []
    gain = ch["pr_auc"] - champ["pr_auc"]
    if gain < cfg["min_pr_auc_gain"]:
        reasons.append(f"gain PR-AUC {gain:+.4f} < {cfg['min_pr_auc_gain']} exigé")
    if ch["recall"] < champ["recall"] - cfg["max_recall_drop"]:
        reasons.append(f"recall {ch['recall']:.3f} baisse de plus de {cfg['max_recall_drop']} vs champion {champ['recall']:.3f}")
    return not reasons, reasons or [f"gain PR-AUC {gain:+.4f} et recall maintenu"]


def main():
    params = load_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-file", default=params["train"]["test_file"])
    ap.add_argument("--rollback", action="store_true", help="revenir au modèle précédent")
    args = ap.parse_args()

    mlflow = setup_mlflow()
    client = mlflow.MlflowClient()
    ts = timestamp()

    if args.rollback:
        champ, prev = alias_version(client, "champion"), alias_version(client, "previous")
        if prev is None:
            sys.exit("Rollback impossible : aucun alias 'previous'.")
        client.set_registered_model_alias(MODEL_NAME, "champion", prev)
        client.set_registered_model_alias(MODEL_NAME, "rolled_back", champ)
        client.delete_registered_model_alias(MODEL_NAME, "previous")
        rec = {"timestamp": ts, "action": "rollback", "champion_before": champ, "champion_after": prev,
               "git_commit": git_commit()}
        write_json(f"evidence/decisions/rollback_{ts}.json", rec)
        print(f"ROLLBACK : champion v{champ} -> v{prev}")
        return

    ch = alias_version(client, "challenger")
    if ch is None:
        sys.exit("Aucun challenger : la quality gate n'a rien accepté.")
    champ = alias_version(client, "champion")
    schema = load_schema()
    test = pd.read_csv(ROOT / args.test_file)
    thr = params["train"]["threshold"]
    m_ch = evaluate(mlflow, f"models:/{MODEL_NAME}/{ch}", test, schema, thr)
    m_champ = evaluate(mlflow, f"models:/{MODEL_NAME}/{champ}", test, schema, thr) if champ else None

    ok, reasons = promotion_rule(m_ch, m_champ, params["promotion"])
    if ok:
        if champ:
            client.set_registered_model_alias(MODEL_NAME, "previous", champ)
        client.set_registered_model_alias(MODEL_NAME, "champion", ch)
    rec = {"timestamp": ts, "action": "promotion" if ok else "non_promotion", "challenger": ch,
           "champion_before": champ, "champion_after": ch if ok else champ,
           "metrics_challenger": m_ch, "metrics_champion": m_champ, "rules": params["promotion"],
           "reasons": reasons, "test_file": args.test_file, "git_commit": git_commit()}
    write_json(f"evidence/decisions/promotion_{ts}.json", rec)
    print(f"{'PROMOTION' if ok else 'NON-PROMOTION'} : challenger v{ch} vs champion v{champ}")
    for r in reasons:
        print("  -", r)


if __name__ == "__main__":
    main()
