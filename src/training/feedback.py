"""Tâche 6 : boucle de feedback. Compare prédictions du champion et réalité, décide : attendre, garder ou réentraîner."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from common import (MODEL_NAME, ROOT, compute_metrics, load_params, load_schema, load_xy,
                    setup_mlflow, timestamp, write_json)


def feedback_decision(n_rows, metrics, cfg) -> dict:
    if n_rows < cfg["min_rows"]:
        return {"decision": "wait", "reason": f"{n_rows} retours < {cfg['min_rows']} minimum"}
    if metrics["recall"] < cfg["retrain_if_recall_below"]:
        return {"decision": "retrain", "reason": f"recall réel {metrics['recall']:.3f} < {cfg['retrain_if_recall_below']}"}
    return {"decision": "keep", "reason": "performance réelle conforme"}


def main():
    params = load_params()
    cfg = params["feedback"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback-file", default=cfg["file"])
    args = ap.parse_args()

    schema = load_schema()
    fb = pd.read_csv(ROOT / args.feedback_file)   # colonnes : features + cible réelle (observée plus tard)
    mlflow = setup_mlflow()
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    X, y = load_xy(fb, schema)
    metrics = compute_metrics(y, model.predict_proba(X)[:, 1], params["train"]["threshold"])
    verdict = feedback_decision(len(fb), metrics, cfg)

    rec = {"timestamp": timestamp(), "n_feedback": len(fb), "metrics_reelles": metrics, **verdict}
    if verdict["decision"] == "retrain":
        train = pd.read_csv(ROOT / params["train"]["train_file"])
        aug = pd.concat([train, fb[[c for c in train.columns if c in fb.columns]]], ignore_index=True)
        aug_path = ROOT / "data" / "processed" / "train_augmented.csv"
        aug.to_csv(aug_path, index=False)
        rec["action"] = "py src/training/train.py --train-file data/processed/train_augmented.csv"
        rec["train_augmented_rows"] = len(aug)
    write_json(f"evidence/decisions/feedback_{rec['timestamp']}.json", rec)
    print(f"Feedback ({len(fb)} lignes) : recall réel={metrics['recall']:.3f} precision={metrics['precision']:.3f} -> {verdict['decision'].upper()}")
    print("  ", verdict["reason"])
    if "action" in rec:
        print("   Étape suivante :", rec["action"], "puis gate.py et promote.py")


if __name__ == "__main__":
    main()
