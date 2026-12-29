import json

import duckdb
import numpy as np
import pytest
import xgboost as xgb

from fraud_copilot.risk_model import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    RiskScorer,
    best_f1_threshold,
    evaluate,
    learn_categories,
    to_matrix,
    _select,
)


def test_model_finds_the_planted_signal(built):
    test = built[2]["test"]
    assert test["pr_auc"] > 3 * test["fraud_rate"]


def test_ids_and_labels_are_not_features():
    assert not {"tx_id", "is_fraud", "account_id", "device_id", "tx_dt", "tx_day"} & set(FEATURES)


def test_empty_and_unseen_categories_become_missing():
    import pandas as pd

    df = pd.DataFrame({c: [1.0, 2.0] for c in NUMERIC} | {c: ["a", "b"] for c in CATEGORICAL})
    df["id_30"] = None
    categories = learn_categories(df)
    df["card4"] = ["a", "never seen"]
    matrix = to_matrix(df, categories)
    assert matrix["card4"].isna().tolist() == [False, True]
    assert len(matrix["id_30"].cat.categories) == 1


def test_threshold_and_metrics_on_a_hand_worked_example():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.6, 0.7, 0.9])
    assert best_f1_threshold(y, scores) == pytest.approx(0.7)
    result = evaluate(y, scores, 0.5)
    assert result["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["recall"] == 1.0


def test_risk_score_is_json_ready_and_matches_batch_scoring(built):
    paths = built[0]
    scorer = RiskScorer(paths)
    result = scorer.risk_score(1005)
    json.dumps(result)
    assert 0 <= result["score"] <= 1
    assert len(result["top_factors"]) == 5

    model = xgb.XGBClassifier()
    model.load_model(paths.models / "xgb.json")
    categories = json.loads((paths.models / "xgb_meta.json").read_text())["categories"]
    with duckdb.connect(str(paths.db), read_only=True) as con:
        rows = con.execute(_select("WHERE tx_id BETWEEN 1000 AND 1010 ORDER BY tx_id")).df()
    batch = model.predict_proba(to_matrix(rows, categories))[:, 1]
    assert result["score"] == pytest.approx(float(batch[5]), abs=1e-4)


def test_unknown_transaction_returns_an_error(built):
    assert "error" in RiskScorer(built[0]).risk_score(-1)
