import json

import duckdb
import pytest

from fraud_copilot.graph import build_graph, graph_context, neighbors, to_dot
from fraud_copilot.sandbox import open_sandbox, run_query


@pytest.fixture
def case(built):
    """A late payment with a device, so there is plenty of history."""
    paths = built[0]
    with duckdb.connect(str(paths.db), read_only=True) as con:
        tx_id = con.execute(
            "SELECT max(tx_id) FROM transactions WHERE device_id IS NOT NULL"
        ).fetchone()[0]
    con = open_sandbox(paths.db, tx_id)
    yield paths, con, tx_id
    con.close()


def test_agent_cannot_see_the_future_or_late_reports(built):
    paths = built[0]
    con = open_sandbox(paths.db, 3000)
    now = run_query(con, "SELECT tx_time_seconds t FROM payments WHERE tx_id = 3000")["rows"][0]["t"]
    latest = run_query(con, "SELECT max(tx_time_seconds) t FROM payments")["rows"][0]["t"]
    reported = {r[0] for r in con.execute("SELECT tx_id FROM fraud_reports").fetchall()}
    con.close()
    assert latest == now
    with duckdb.connect(str(paths.db), read_only=True) as full:
        expected = {
            r[0]
            for r in full.execute(
                "SELECT tx_id FROM labels WHERE is_fraud = 1 AND visible_from_dt <= ?", [now]
            ).fetchall()
        }
    assert reported == expected
    assert 3000 not in reported


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE payments",
        "SELECT 1; SELECT 2",
        "SELECT * FROM read_csv('/etc/passwd')",
        "ATTACH 'x.db'",
        "SET enable_external_access = true",
        "SELECT is_fraud FROM payments",
        "SELEC 1",
    ],
)
def test_unsafe_or_broken_sql_returns_an_error(case, sql):
    assert "error" in run_query(case[1], sql)


def test_sql_allows_with_and_caps_rows(case):
    result = run_query(case[1], "WITH p AS (SELECT * FROM payments) SELECT tx_id FROM p")
    assert len(result["rows"]) == 20
    assert result["truncated"]
    wide = run_query(case[1], "SELECT * FROM payments")
    assert len(json.dumps(wide["rows"])) <= 3000 and wide["truncated"]


def test_graph_links_case_to_its_account_and_device(case):
    _, con, tx_id = case
    g = build_graph(con, tx_id)
    account, device = g.graph["account"], g.graph["device"]
    assert g.has_edge(account, f"T_{tx_id}")
    assert g.has_edge(f"T_{tx_id}", device)
    assert neighbors(g, account)["devices"]
    assert "error" in neighbors(g, "A_missing")
    assert "digraph" in to_dot(g)


def test_context_counts_match_sql(case):
    _, con, tx_id = case
    g = build_graph(con, tx_id)
    context = graph_context(g)
    accounts = con.execute(
        "SELECT count(DISTINCT account_id) FROM payments WHERE device_id = ?", [g.graph["device"]]
    ).fetchone()[0]
    assert context["device"]["account_count"] == accounts
    assert context["linked_account_count"] == accounts - 1


def test_common_device_is_not_followed(case, monkeypatch):
    monkeypatch.setattr("fraud_copilot.graph.MAX_ACCOUNTS_PER_DEVICE", 1)
    _, con, tx_id = case
    context = graph_context(build_graph(con, tx_id))
    assert context["device"]["too_common"] is True
    assert context["linked_account_count"] == 0
