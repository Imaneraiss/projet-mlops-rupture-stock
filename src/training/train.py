"""Tâche 1 : entraîne régression logistique + LightGBM, trace dans MLflow, enregistre le meilleur modèle."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml
from common import (MODEL_NAME, ROOT, compute_metrics, git_commit, load_params, load_schema,
                    load_xy, setup_mlflow, sha256, write_json)
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    params = load_params()
    cfg = params["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default=cfg["train_file"])
    ap.add_argument("--test-file", default=cfg["test_file"])
    args = ap.parse_args()

    schema = load_schema()
    train_path, test_path = ROOT / args.train_file, ROOT / args.test_file
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    Xtr, ytr = load_xy(train, schema)
    Xte, yte = load_xy(test, schema)

    models = {
        "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=1000, class_weight="balanced",
                                                   random_state=cfg["seed"])),
        "lightgbm": LGBMClassifier(**cfg["lightgbm"], random_state=cfg["seed"], verbose=-1),
    }

    mlflow = setup_mlflow()
    mlflow.set_experiment("stockout")
    results = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(Xtr, ytr)
            metrics = compute_metrics(yte, model.predict_proba(Xte)[:, 1], cfg["threshold"])
            mlflow.log_params({"model": name, "threshold": cfg["threshold"], "seed": cfg["seed"],
                               "n_features": len(schema["features"]),
                               **({f"lgbm_{k}": v for k, v in cfg["lightgbm"].items()} if name == "lightgbm" else {})})
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"train_file": args.train_file, "train_sha256": sha256(train_path),
                             "test_sha256": sha256(test_path), "git_commit": git_commit()})
            mlflow.log_artifact(str(ROOT / "schemas" / "features.json"))
            mlflow.log_artifact(str(ROOT / "params.yaml"))
            info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
            results[name] = {"run_id": run.info.run_id, "metrics": metrics, "model_uri": info.model_uri}
            print(f"{name:9s} recall={metrics['recall']:.3f} precision={metrics['precision']:.3f} pr_auc={metrics['pr_auc']:.3f}")

    best = max(results, key=lambda k: results[k]["metrics"]["pr_auc"])
    mv = mlflow.register_model(results[best]["model_uri"], MODEL_NAME)
    client = mlflow.MlflowClient()
    client.set_model_version_tag(MODEL_NAME, mv.version, "algorithm", best)
    summary = {"model_name": MODEL_NAME, "version": str(mv.version), "algorithm": best,
               "run_id": results[best]["run_id"], "metrics": results[best]["metrics"],
               "train_sha256": sha256(train_path)}
    write_json("evidence/last_run.json", summary)
    print(f"\nMeilleur : {best} (PR-AUC) -> enregistré {MODEL_NAME} v{mv.version} (aucun alias posé : c'est la quality gate qui décide)")


if __name__ == "__main__":
    main()
