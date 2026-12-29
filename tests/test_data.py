import zipfile

import duckdb
import pytest

from fraud_copilot.config import Paths
from fraud_copilot.data import find_csv


def query(paths, sql):
    with duckdb.connect(str(paths.db), read_only=True) as con:
        return con.execute(sql).fetchall()


def test_join_keeps_every_row_once(built):
    _, report, _ = built
    assert report["rows"] == 4000
    assert report["duplicate_ids"] == 0
    assert report["share_with_device"] == 0.25


def test_fake_data_is_not_mistaken_for_the_real_dataset(built):
    assert built[1]["matches_published_size"] is False


def test_label_is_not_in_the_transactions_table(built):
    columns = {r[0] for r in query(built[0], "DESCRIBE transactions")}
    assert "is_fraud" not in columns
    assert "v1" not in columns


def test_splits_do_not_overlap_in_time(built):
    ranges = dict(
        (s, (lo, hi))
        for s, lo, hi in query(
            built[0],
            "SELECT split, min(tx_dt), max(tx_dt) FROM splits "
            "JOIN transactions USING (tx_id) GROUP BY split",
        )
    )
    assert ranges["train"][1] < ranges["validation"][0]
    assert ranges["validation"][1] < ranges["test"][0]


def test_same_card_on_different_days_is_one_account(built):
    rows = query(built[0], "SELECT account_id FROM transactions WHERE card1 = 9999")
    assert len(rows) == 2
    assert rows[0] == rows[1]


def test_zipped_download_is_unpacked(tmp_path):
    paths = Paths(tmp_path)
    paths.raw.mkdir(parents=True)
    with zipfile.ZipFile(paths.raw / "a.csv.zip", "w") as z:
        z.writestr("a.csv", "x\n1\n")
    assert find_csv(paths.raw, "a.csv").read_text().startswith("x")


def test_missing_file_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle.com"):
        find_csv(tmp_path, "train_transaction.csv")
