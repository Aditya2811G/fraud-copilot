"""Train the XGBoost baseline and expose risk_score() for the agents.

Run: python -m fraud_copilot.risk_model
"""

import json

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fraud_copilot.config import SEED, Paths
from fraud_copilot.data import ID_NUMERIC, ID_TEXT, TX_NUMERIC, TX_TEXT

NUMERIC = ["amount", "hour"] + [c.lower() for c in TX_NUMERIC + ID_NUMERIC]
CATEGORICAL = [c.lower() for c in TX_TEXT + ID_TEXT]
FEATURES = NUMERIC + CATEGORICAL
MAX_CATEGORIES = 100  # rarer values are treated as missing


def _select(where: str) -> str:
    columns = ", ".join(c for c in FEATURES if c != "hour")
    return f"SELECT tx_id, (tx_dt // 3600) % 24 AS hour, {columns} FROM transactions {where}"


def learn_categories(train: pd.DataFrame) -> dict[str, list[str]]:
    """Pick category values from training data only, so nothing leaks back."""
    return {
        # XGBoost needs at least one category, even for an empty column.
        c: sorted(train[c].value_counts().index[:MAX_CATEGORIES].tolist()) or ["(none)"]
        for c in CATEGORICAL
    }


def to_matrix(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Turn raw columns into model input. Unseen categories become missing."""
    out = {c: pd.to_numeric(df[c]).astype("float32") for c in NUMERIC}
    for c in CATEGORICAL:
        known = df[c].where(df[c].isin(categories[c]))
        out[c] = pd.Categorical(known, categories=categories[c])
    return pd.DataFrame(out, index=df.index)[FEATURES]


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    caught = int((flagged & (y == 1)).sum())
    return {
        "rows": len(y),
        "fraud_rate": round(float(y.mean()), 5),  # PR-AUC of random guessing
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "precision": round(caught / max(int(flagged.sum()), 1), 4),
        "recall": round(caught / max(int(y.sum()), 1), 4),
        "flagged": int(flagged.sum()),
    }


def train(paths: Paths, rounds: int = 600) -> dict:
    """Train on old data, tune on the middle, test once on the newest."""
    con = duckdb.connect(str(paths.db), read_only=True)
    try:
        frames, targets = {}, {}
        for split in ("train", "validation", "test"):
            where = f"WHERE tx_id IN (SELECT tx_id FROM splits WHERE split = '{split}')"
            df = con.execute(_select(where) + " ORDER BY tx_id").df()
            y = con.execute(
                "SELECT is_fraud FROM labels JOIN splits USING (tx_id) "
                "WHERE split = ? ORDER BY tx_id",
                [split],
            ).df()["is_fraud"]
            frames[split], targets[split] = df, y.to_numpy()
    finally:
        con.close()

    categories = learn_categories(frames["train"])
    x = {s: to_matrix(frames.pop(s), categories) for s in list(frames)}

    model = xgb.XGBClassifier(
        n_estimators=rounds,
        learning_rate=0.08,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.6,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(
        x["train"],
        targets["train"],
        eval_set=[(x["validation"], targets["validation"])],
        verbose=50,
    )

    validation_scores = model.predict_proba(x["validation"])[:, 1]
    test_scores = model.predict_proba(x["test"])[:, 1]
    threshold = best_f1_threshold(targets["validation"], validation_scores)
    metrics = {
        "trees_used": int(model.best_iteration) + 1,
        "threshold": threshold,
        "validation": evaluate(targets["validation"], validation_scores, threshold),
        "test": evaluate(targets["test"], test_scores, threshold),
    }

    paths.models.mkdir(parents=True, exist_ok=True)
    model.save_model(paths.models / "xgb.json")
    metadata = {
        "categories": categories,
        "threshold": threshold,
        # 0th to 100th percentile, to turn a raw score into "riskier than X%".
        "score_percentiles": np.percentile(validation_scores, range(101)).tolist(),
    }
    (paths.models / "xgb_meta.json").write_text(json.dumps(metadata))
    return metrics


class RiskScorer:
    """Loads the saved model once and scores single transactions."""

    def __init__(self, paths: Paths):
        self._db = str(paths.db)
        self._booster = xgb.Booster()
        self._booster.load_model(paths.models / "xgb.json")
        self._meta = json.loads((paths.models / "xgb_meta.json").read_text())

    def risk_score(self, tx_id: int, top: int = 5) -> dict:
        """Return the fraud score and the features that moved it most."""
        with duckdb.connect(self._db, read_only=True) as con:
            row = con.execute(_select("WHERE tx_id = ?"), [tx_id]).df()
        if row.empty:
            return {"error": f"transaction {tx_id} not found"}

        matrix = xgb.DMatrix(to_matrix(row, self._meta["categories"]), enable_categorical=True)
        end = (0, self._booster.best_iteration + 1)
        score = float(self._booster.predict(matrix, iteration_range=end)[0])
        # Contributions are in log-odds: positive pushes towards fraud.
        effects = self._booster.predict(matrix, pred_contribs=True, iteration_range=end)[0][:-1]
        order = np.argsort(-np.abs(effects))[:top]
        below = np.searchsorted(self._meta["score_percentiles"], score, side="right")
        return {
            "tx_id": tx_id,
            "score": round(score, 4),
            "riskier_than_percent": int(min(max(below - 1, 0), 100)),
            "flagged": score >= self._meta["threshold"],
            "top_factors": [
                {
                    "feature": FEATURES[i],
                    "value": _plain(row.iloc[0][FEATURES[i]]),
                    "effect": round(float(effects[i]), 3),
                }
                for i in order
            ],
        }


def _plain(value):
    """Convert numpy and missing values to types that JSON can hold."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def main() -> None:
    paths = Paths()
    metrics = train(paths)
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "xgb_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    with duckdb.connect(str(paths.db), read_only=True) as con:
        example = con.execute(
            "SELECT min(tx_id) FROM splits WHERE split = 'test'"
        ).fetchone()[0]
    print("\nExample risk_score() call:")
    print(json.dumps(RiskScorer(paths).risk_score(example), indent=2))


if __name__ == "__main__":
    main()
