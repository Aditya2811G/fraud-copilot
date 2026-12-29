import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch_geometric")

from fraud_copilot.gnn_elliptic import load, run


def test_gnn_runs_on_a_tiny_fake_dataset(tmp_path):
    rng = np.random.default_rng(0)
    n = 980
    ids = np.arange(5000, 5000 + n)
    step = np.repeat(np.arange(1, 50), 20)
    illicit = rng.random(n) < 0.3
    x = rng.normal(size=(n, 6)) + illicit[:, None]
    pd.DataFrame(np.column_stack([ids, step, x])).astype({0: int, 1: int}).to_csv(
        tmp_path / "elliptic_txs_features.csv", header=False, index=False
    )
    label = np.where(illicit, "1", "2").astype(object)
    label[::10] = "unknown"
    pd.DataFrame({"txId": ids, "class": label}).to_csv(
        tmp_path / "elliptic_txs_classes.csv", index=False
    )
    pd.DataFrame({"txId1": ids[:-1], "txId2": ids[1:]}).to_csv(
        tmp_path / "elliptic_txs_edgelist.csv", index=False
    )
    data = load(tmp_path)
    assert data["x"].shape == (n, 6)
    assert (data["y"] == -1).sum() == 98
    models = run(tmp_path, epochs=30)["models"]
    assert models["GraphSAGE"]["pr_auc"] > 0.5
    assert models["XGBoost"]["pr_auc"] > 0.5
