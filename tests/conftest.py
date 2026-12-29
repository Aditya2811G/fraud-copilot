"""Made-up data in the Kaggle file format. It tests the code, not the model.

Nothing here is ever written to results/, so test scores cannot be mistaken
for real ones.
"""

import numpy as np
import pandas as pd
import pytest

from fraud_copilot.config import SECONDS_PER_DAY, Paths
from fraud_copilot.data import ID_NUMERIC, ID_TEXT, TX_NUMERIC, TX_TEXT, build_database
from fraud_copilot.risk_model import train

ROWS = 4000


def write_fake_csvs(paths: Paths, rows: int = ROWS) -> None:
    rng = np.random.default_rng(0)
    fraud = (rng.random(rows) < 0.08).astype(int)
    seconds = np.sort(rng.integers(SECONDS_PER_DAY, 180 * SECONDS_PER_DAY, rows))
    tx = pd.DataFrame(
        {
            "TransactionID": np.arange(1000, 1000 + rows),
            "isFraud": fraud,
            "TransactionDT": seconds,
            "TransactionAmt": np.round(rng.gamma(2, 50, rows) + fraud * 150, 2),
        }
    )
    for c in TX_NUMERIC:
        tx[c] = rng.integers(0, 50, rows).astype(float)
    tx["C1"] += fraud * 40
    for c in TX_TEXT:
        tx[c] = rng.choice(["a", "b", None], rows)
    tx["V1"] = 1.0  # a column the loader should skip

    # Two payments by one card, five days apart: must become one account.
    base_day = seconds[0] // SECONDS_PER_DAY
    tx.loc[0, ["card1", "addr1", "D1"]] = [9999, 300, 10]
    tx.loc[1, ["card1", "addr1"]] = [9999, 300]
    tx.loc[1, "D1"] = 10 + tx.loc[1, "TransactionDT"] // SECONDS_PER_DAY - base_day

    identity = tx.loc[::4, ["TransactionID"]].copy()
    for c in ID_NUMERIC:
        identity[c] = rng.random(len(identity))
    for c in ID_TEXT:
        identity[c] = rng.choice(["x", "y", "z"], len(identity))

    paths.raw.mkdir(parents=True)
    tx.to_csv(paths.raw / "train_transaction.csv", index=False)
    identity.to_csv(paths.raw / "train_identity.csv", index=False)


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    paths = Paths(tmp_path_factory.mktemp("fraud"))
    write_fake_csvs(paths)
    report = build_database(paths)
    metrics = train(paths, rounds=60)
    return paths, report, metrics
