import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from training.gate import decide  # noqa: E402
from training.promote import promotion_rule  # noqa: E402
from training.feedback import feedback_decision  # noqa: E402

GATE = {"min_recall": 0.60, "min_precision": 0.30}
PROMO = {"min_pr_auc_gain": 0.005, "max_recall_drop": 0.02}


def test_gate_accepts_nominal_case():
    assert decide({"recall": 0.72, "precision": 0.41}, [], GATE)["decision"] == "accept"


def test_gate_rejects_low_recall():
    v = decide({"recall": 0.40, "precision": 0.50}, [], GATE)
    assert v["decision"] == "reject" and "recall" in v["reasons"][0]


def test_gate_rejects_corrupted_data_even_without_metrics():
    bad = [{"dataset": "test", "check": "valeurs_manquantes", "detail": "30 %"}]
    assert decide(None, bad, GATE)["decision"] == "reject"


def test_promotion_rules():
    champ = {"pr_auc": 0.50, "recall": 0.70}
    assert promotion_rule({"pr_auc": 0.52, "recall": 0.70}, champ, PROMO)[0]            # meilleur -> promu
    assert not promotion_rule({"pr_auc": 0.501, "recall": 0.70}, champ, PROMO)[0]       # gain insuffisant
    assert not promotion_rule({"pr_auc": 0.60, "recall": 0.60}, champ, PROMO)[0]        # recall dégradé
    assert promotion_rule({"pr_auc": 0.1, "recall": 0.1}, None, PROMO)[0]               # premier modèle


def test_feedback_decisions():
    cfg = {"min_rows": 200, "retrain_if_recall_below": 0.55}
    assert feedback_decision(50, {"recall": 0.1}, cfg)["decision"] == "wait"
    assert feedback_decision(500, {"recall": 0.4}, cfg)["decision"] == "retrain"
    assert feedback_decision(500, {"recall": 0.7}, cfg)["decision"] == "keep"
