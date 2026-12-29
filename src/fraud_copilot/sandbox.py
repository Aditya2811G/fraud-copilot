"""A private database for one case, holding only what was known at that moment.

Everything the agents can see comes from here. Future payments and unreported
fraud are never copied in, so no query can reach them.
"""

import json
import threading
from pathlib import Path

import duckdb

MAX_ROWS = 20
MAX_RESULT_CHARS = 3000  # keeps prompts under the free tokens-per-minute limit
QUERY_TIMEOUT_SECONDS = 10

# Readable names help the model write correct SQL.
PAYMENT_COLUMNS = {
    "tx_id": "tx_id",
    "tx_dt": "tx_time_seconds",
    "tx_day": "tx_day",
    "amount": "amount",
    "productcd": "product_code",
    "account_id": "account_id",
    "device_id": "device_id",
    "card4": "card_network",
    "card6": "card_type",
    "addr1": "billing_region",
    "p_emaildomain": "buyer_email_domain",
    "r_emaildomain": "recipient_email_domain",
    "d1": "days_since_card_first_seen",
    "devicetype": "device_type",
    "deviceinfo": "device_name",
    "id_30": "operating_system",
    "id_31": "browser",
}

SCHEMA = (
    "payments(" + ", ".join(PAYMENT_COLUMNS.values()) + ")\n"
    "fraud_reports(tx_id)  -- earlier payments already confirmed as fraud"
)


def open_sandbox(db: Path, tx_id: int) -> duckdb.DuckDBPyConnection:
    """Copy the past, as seen from this payment, into an in-memory database."""
    con = duckdb.connect()
    con.execute("SET memory_limit = '1GB'")
    escaped = str(db).replace("'", "''")
    con.execute(f"ATTACH '{escaped}' AS source (READ_ONLY)")
    row = con.execute("SELECT tx_dt FROM source.transactions WHERE tx_id = ?", [tx_id]).fetchone()
    if row is None:
        con.close()
        raise ValueError(f"transaction {tx_id} not found")
    now = row[0]

    columns = ", ".join(f"{raw} AS {name}" for raw, name in PAYMENT_COLUMNS.items())
    con.execute(
        f"CREATE TABLE payments AS SELECT {columns} FROM source.transactions "
        "WHERE tx_dt < ? OR tx_id = ?",
        [now, tx_id],
    )
    con.execute(
        "CREATE TABLE fraud_reports AS SELECT tx_id FROM source.labels "
        "WHERE is_fraud = 1 AND visible_from_dt <= ?",
        [now],
    )
    con.execute("DETACH source")
    con.execute("SET enable_external_access = false")  # no files, no network
    con.execute("SET lock_configuration = true")  # and SQL cannot turn it back on
    return con


def run_query(con: duckdb.DuckDBPyConnection, sql: str) -> dict:
    """Run one SELECT and return plain rows, or an error the agent can read."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as error:
        return {"error": str(error)[:300]}
    if len(statements) != 1 or not str(statements[0].type).upper().endswith("SELECT"):
        return {"error": "Only a single SELECT statement is allowed."}

    timer = threading.Timer(QUERY_TIMEOUT_SECONDS, con.interrupt)
    timer.start()
    try:
        cursor = con.execute(sql)
        names = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except duckdb.Error as error:
        return {"error": str(error)[:300]}
    finally:
        timer.cancel()
    kept = [dict(zip(names, map(tidy, r))) for r in rows[:MAX_ROWS]]
    while len(kept) > 1 and len(json.dumps(kept)) > MAX_RESULT_CHARS:
        kept.pop()
    return {"rows": kept, "truncated": len(rows) > len(kept)}


def tidy(value):
    """Make a database value JSON-safe and short."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return str(value)
