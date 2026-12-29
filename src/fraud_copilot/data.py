"""Load the IEEE-CIS CSV files into DuckDB.

Creates two tables:
  transactions  one row per payment, with inferred account_id and device_id
  labels        the fraud answer, kept apart so agents can be denied access

Run: python -m fraud_copilot.data
"""

import json
import zipfile
from pathlib import Path

import duckdb

from fraud_copilot.config import (
    EXPECTED_FRAUDS,
    EXPECTED_ROWS,
    LABEL_DELAY_DAYS,
    SECONDS_PER_DAY,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
    Paths,
)

# About 60 of the 430+ columns. The V1-V339 columns are skipped: they are
# unexplained, so an agent could not use them as evidence, and they need far
# more memory.
TX_NUMERIC = (
    ["card1", "card2", "card3", "card5", "addr1", "addr2", "dist1"]
    + [f"C{i}" for i in range(1, 15)]
    + ["D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15"]
)
TX_TEXT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [
    f"M{i}" for i in range(1, 10)
]
ID_NUMERIC = ["id_01", "id_02", "id_05", "id_06"]
ID_TEXT = ["DeviceType", "DeviceInfo", "id_30", "id_31", "id_33"]


def find_csv(raw: Path, name: str) -> Path:
    """Return the CSV path, unzipping it first if needed."""
    csv = raw / name
    archive = raw / f"{name}.zip"
    if not csv.exists() and archive.exists():
        with zipfile.ZipFile(archive) as z:
            z.extract(name, raw)
    if not csv.exists():
        raise FileNotFoundError(
            f"{csv} not found. Download it from the Data tab of "
            "https://www.kaggle.com/competitions/ieee-fraud-detection"
        )
    return csv


def _columns(alias: str, numeric: list[str], text: list[str]) -> str:
    # CAST, not TRY_CAST: a corrupt value should stop the load, not become NULL.
    parts = [f'CAST({alias}."{c}" AS DOUBLE) AS {c.lower()}' for c in numeric]
    parts += [f'{alias}."{c}" AS {c.lower()}' for c in text]
    return ",\n            ".join(parts)


def build_database(paths: Paths) -> dict:
    """Build the DuckDB file and return a short data report."""
    tx_csv = find_csv(paths.raw, "train_transaction.csv")
    id_csv = find_csv(paths.raw, "train_identity.csv")
    paths.db.unlink(missing_ok=True)

    con = duckdb.connect(str(paths.db))
    try:
        con.execute("SET memory_limit = '3GB'")
        # all_varchar avoids wrong type guesses; we cast the columns we keep.
        con.execute(
            f"""
            CREATE TEMP TABLE staged AS
            SELECT
                CAST(t.TransactionID AS BIGINT) AS tx_id,
                CAST(t.isFraud AS INTEGER) AS is_fraud,
                CAST(t.TransactionDT AS BIGINT) AS tx_dt,
                CAST(t.TransactionDT AS BIGINT) // {SECONDS_PER_DAY} AS tx_day,
                CAST(t.TransactionAmt AS DOUBLE) AS amount,
                {_columns("t", TX_NUMERIC, TX_TEXT)},
                {_columns("i", ID_NUMERIC, ID_TEXT)}
            FROM read_csv(?, header = true, all_varchar = true) t
            LEFT JOIN read_csv(?, header = true, all_varchar = true) i
                ON t.TransactionID = i.TransactionID
            """,
            [str(tx_csv), str(id_csv)],
        )

        # d1 behaves like "days since this card was first seen", so
        # tx_day - d1 stays constant for one card. That makes it a useful key.
        con.execute(
            """
            CREATE TABLE transactions AS
            SELECT
                * EXCLUDE (is_fraud),
                CASE WHEN card1 IS NOT NULL AND d1 IS NOT NULL THEN
                    'A_' || left(md5(concat_ws('|', card1,
                        coalesce(CAST(addr1 AS VARCHAR), 'none'), tx_day - d1)), 12)
                END AS account_id,
                CASE WHEN deviceinfo IS NOT NULL THEN
                    'D_' || left(md5(concat_ws('|', deviceinfo,
                        coalesce(id_30, '?'), coalesce(id_31, '?'),
                        coalesce(id_33, '?'))), 12)
                END AS device_id
            FROM staged
            ORDER BY tx_dt, tx_id
            """
        )
        con.execute(
            f"""
            CREATE TABLE labels AS
            SELECT tx_id, is_fraud,
                   tx_dt + {LABEL_DELAY_DAYS * SECONDS_PER_DAY} AS visible_from_dt
            FROM staged
            """
        )

        train_end, validation_end = con.execute(
            "SELECT quantile_disc(tx_dt, ?), quantile_disc(tx_dt, ?) FROM transactions",
            [TRAIN_FRACTION, TRAIN_FRACTION + VALIDATION_FRACTION],
        ).fetchone()
        con.execute(
            f"""
            CREATE TABLE splits AS
            SELECT tx_id, CASE WHEN tx_dt <= {train_end} THEN 'train'
                               WHEN tx_dt <= {validation_end} THEN 'validation'
                               ELSE 'test' END AS split
            FROM transactions
            """
        )
        return _report(con)
    finally:
        con.close()


def _report(con: duckdb.DuckDBPyConnection) -> dict:
    rows, unique_ids, frauds = con.execute(
        "SELECT count(*), count(DISTINCT tx_id), sum(is_fraud) FROM labels"
    ).fetchone()
    accounts, devices, with_device = con.execute(
        "SELECT count(DISTINCT account_id), count(DISTINCT device_id), "
        "count(device_id) FROM transactions"
    ).fetchone()
    biggest_device = con.execute(
        "SELECT coalesce(max(n), 0) FROM (SELECT count(DISTINCT account_id) AS n "
        "FROM transactions WHERE device_id IS NOT NULL GROUP BY device_id)"
    ).fetchone()[0]
    split_rows = con.execute(
        "SELECT split, count(*), avg(is_fraud) FROM splits JOIN labels USING (tx_id) "
        "GROUP BY split"
    ).fetchall()
    return {
        "rows": rows,
        "duplicate_ids": rows - unique_ids,
        "frauds": int(frauds),
        "fraud_rate": round(frauds / rows, 5),
        "matches_published_size": rows == EXPECTED_ROWS and frauds == EXPECTED_FRAUDS,
        "inferred_accounts": accounts,
        "device_fingerprints": devices,
        "share_with_device": round(with_device / rows, 4),
        "most_accounts_on_one_device": biggest_device,
        "splits": {s: {"rows": n, "fraud_rate": round(r, 5)} for s, n, r in split_rows},
    }


def main() -> None:
    paths = Paths()
    report = build_database(paths)
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["matches_published_size"]:
        print("\nWARNING: size differs from the published dataset. Check the download.")


if __name__ == "__main__":
    main()
