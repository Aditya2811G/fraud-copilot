"""Optional extra: a small GNN against XGBoost on the Elliptic Bitcoin dataset.

Download "Elliptic Data Set" from Kaggle and put the three CSV files in
data/elliptic/. Free Colab is the easiest place to run this.

Run: python -m fraud_copilot.gnn_elliptic
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score
from torch_geometric.nn import SAGEConv

from fraud_copilot.config import SEED, Paths
from fraud_copilot.risk_model import best_f1_threshold

# Payments are grouped into 49 time steps. Old steps train, new steps test.
LAST_TRAIN_STEP, LAST_VALIDATION_STEP = 29, 34


class GraphSAGE(torch.nn.Module):
    """Two rounds of message passing, so each node sees two hops away."""

    def __init__(self, features: int, hidden: int = 128):
        super().__init__()
        self.first = SAGEConv(features, hidden)
        self.second = SAGEConv(hidden, hidden)
        # The shortcut lets a node keep its own features alongside its neighbours'.
        self.output = torch.nn.Linear(hidden + features, 1)

    def forward(self, x, edges):
        h = F.dropout(F.relu(self.first(x, edges)), 0.3, self.training)
        h = F.relu(self.second(h, edges))
        return self.output(torch.cat([h, x], dim=1)).squeeze(1)


def load(folder: Path) -> dict:
    features = pd.read_csv(folder / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(folder / "elliptic_txs_classes.csv", dtype=str)
    edges = pd.read_csv(folder / "elliptic_txs_edgelist.csv")

    ids = features[0].to_numpy()
    position = {tx: i for i, tx in enumerate(ids)}
    label = dict(zip(classes["txId"].astype(np.int64), classes["class"]))
    # "1" is illicit, "2" is licit, anything else is unknown (-1).
    y = np.array([{"1": 1, "2": 0}.get(label.get(tx), -1) for tx in ids])
    links = np.stack([edges["txId1"].map(position), edges["txId2"].map(position)])
    return {
        "x": features.iloc[:, 2:].to_numpy(dtype=np.float32),
        "step": features[1].to_numpy(),
        "y": y,
        # Both directions, so messages flow from payer and payee alike.
        "edges": np.concatenate([links, links[::-1]], axis=1).astype(np.int64),
    }


def scores_for(y, validation, test, all_scores) -> dict:
    threshold = best_f1_threshold(y[validation], all_scores[validation])
    return {
        "pr_auc": round(float(average_precision_score(y[test], all_scores[test])), 4),
        "f1": round(float(f1_score(y[test], all_scores[test] >= threshold)), 4),
    }


def train_gnn(data: dict, masks: dict, epochs: int) -> np.ndarray:
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows = data["x"][data["step"] <= LAST_TRAIN_STEP]
    mean, std = train_rows.mean(0), train_rows.std(0) + 1e-6
    x = torch.tensor((data["x"] - mean) / std, device=device)
    edges = torch.tensor(data["edges"], device=device)
    y = torch.tensor(data["y"], dtype=torch.float32, device=device)
    train = torch.tensor(masks["train"], device=device)

    model = GraphSAGE(x.shape[1]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    weight = ((y[train] == 0).sum() / (y[train] == 1).sum()).sqrt()
    best, best_scores = -1.0, None
    for epoch in range(epochs):
        model.train()
        optimiser.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            model(x, edges)[train], y[train], pos_weight=weight
        )
        loss.backward()
        optimiser.step()
        if epoch % 5 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                scores = torch.sigmoid(model(x, edges)).cpu().numpy()
            v = masks["validation"]
            quality = average_precision_score(data["y"][v], scores[v])
            if quality > best:  # keep the epoch that did best on validation
                best, best_scores = quality, scores
    return best_scores


def run(folder: Path, epochs: int = 200) -> dict:
    data = load(folder)
    y, step, known = data["y"], data["step"], data["y"] >= 0
    masks = {
        "train": known & (step <= LAST_TRAIN_STEP),
        "validation": known & (step > LAST_TRAIN_STEP) & (step <= LAST_VALIDATION_STEP),
        "test": known & (step > LAST_VALIDATION_STEP),
    }
    tree = xgb.XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.1, eval_metric="aucpr",
        early_stopping_rounds=30, random_state=SEED,
    )
    v = masks["validation"]
    tree.fit(data["x"][masks["train"]], y[masks["train"]],
             eval_set=[(data["x"][v], y[v])], verbose=False)
    tree_scores = tree.predict_proba(data["x"])[:, 1]
    gnn_scores = train_gnn(data, masks, epochs)
    return {
        "test_rows": int(masks["test"].sum()),
        "illicit_rate": round(float(y[masks["test"]].mean()), 4),
        "models": {
            "XGBoost": scores_for(y, v, masks["test"], tree_scores),
            "GraphSAGE": scores_for(y, v, masks["test"], gnn_scores),
        },
    }


def main() -> None:
    paths = Paths()
    metrics = run(paths.root / "data" / "elliptic")
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "gnn_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
