"""Tâche 3 : quality gate. Données valides + seuils de recall/précision -> accept (alias challenger) ou reject."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from common import (MODEL_NAME, ROOT, compute_metrics, git_commit, load_params, load_schema,
                    load_xy, setup_mlflow, sha256, timestamp, write_json)
from training.data_quality import check_split, failures, run_checks


def decide(metrics, data_failures, cfg) -> dict:
    reasons = [f"données {f['dataset']}/{f['check']} : {f['detail']}" for f in data_failures]
    if metrics is not None:
        if metrics["recall"] < cfg["min_recall"]:
            reasons.append(f"recall {metrics['recall']:.3f} < seuil {cfg['min_recall']}")
        if metrics["precision"] < cfg["min_precision"]:
            reasons.append(f"précision {metrics['precision']:.3f} < seuil {cfg['min_precision']}")
    return {"decision": "reject" if reasons else "accept", "reasons": reasons}


def main():
    params = load_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default=params["train"]["train_file"])
    ap.add_argument("--test-file", default=params["train"]["test_file"])
    ap.add_argument("--version", default=None, help="version du registre (défaut : dernier entraînement)")
    ap.add_argument("--label", default="nominal", help="nom du scénario (nominal, echec_donnees...)")
    args = ap.parse_args()

    schema = load_schema()
    version = args.version or json.loads((ROOT / "evidence/last_run.json").read_text(encoding="utf-8"))["version"]
    train, test = pd.read_csv(ROOT / args.train_file), pd.read_csv(ROOT / args.test_file)

    checks = (run_checks(train, schema, params["quality"], train, "train")
              + run_checks(test, schema, params["quality"], train, "test")
              + check_split(train, test, schema))
    bad = failures(checks)

    metrics = None
    if not bad:  # on n'évalue pas un modèle sur des données invalides
        mlflow = setup_mlflow()
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
        X, y = load_xy(test, schema)
        metrics = compute_metrics(y, model.predict_proba(X)[:, 1], params["train"]["threshold"])

    verdict = decide(metrics, bad, params["gate"])
    record = {"timestamp": timestamp(), "scenario": args.label, "model": MODEL_NAME, "version": version,
              "thresholds": params["gate"], "metrics": metrics, "data_checks_failed": bad,
              **verdict, "test_file": args.test_file, "test_sha256": sha256(ROOT / args.test_file),
              "git_commit": git_commit()}
    out = write_json(f"evidence/decisions/gate_{args.label}_{record['timestamp']}.json", record)

    mlflow = setup_mlflow()
    client = mlflow.MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version, f"gate_{args.label}", verdict["decision"])
    if verdict["decision"] == "accept":
        client.set_registered_model_alias(MODEL_NAME, "challenger", version)

    print(f"Quality gate [{args.label}] v{version} -> {verdict['decision'].upper()}")
    for r in verdict["reasons"]:
        print("  -", r)
    if metrics:
        print(f"  recall={metrics['recall']:.3f} precision={metrics['precision']:.3f} pr_auc={metrics['pr_auc']:.3f}")
    print(f"Décision journalisée : {out}")
    sys.exit(0 if verdict["decision"] == "accept" else 1)


if __name__ == "__main__":
    main()
