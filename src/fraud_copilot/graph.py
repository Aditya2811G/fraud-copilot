"""The knowledge graph around one case, and the GraphRAG context built from it.

Nodes:  account (A_...), device (D_...), payment (T_<tx_id>)
Edges:  account -MADE-> payment, payment -USED-> device, account -SEEN_ON-> device

Only the neighbourhood of the case is loaded. A NetworkX graph of all 590,540
payments would not help the agent and would strain a laptop.
"""

import duckdb
import networkx as nx

from fraud_copilot.config import MAX_ACCOUNTS_PER_DEVICE
from fraud_copilot.sandbox import tidy

MAX_DEVICES_PER_ACCOUNT = 10
RECENT_PAYMENTS = 5


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list) -> list[dict]:
    cursor = con.execute(sql, params)
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, map(tidy, r))) for r in cursor.fetchall()]


def _add_account(g: nx.MultiDiGraph, con, account: str, case_tx: int) -> None:
    stats = _rows(
        con,
        "SELECT count(*) AS earlier_payments, coalesce(sum(amount), 0) AS earlier_total, "
        "max(amount) AS largest_earlier_amount, count(f.tx_id) AS confirmed_frauds "
        "FROM payments p LEFT JOIN fraud_reports f USING (tx_id) "
        "WHERE account_id = ? AND p.tx_id <> ?",
        [account, case_tx],
    )[0]
    g.add_node(account, kind="account", **stats)
    recent = _rows(
        con,
        "SELECT p.tx_id, amount, tx_day, product_code, device_id, "
        "f.tx_id IS NOT NULL AS confirmed_fraud "
        "FROM payments p LEFT JOIN fraud_reports f USING (tx_id) "
        "WHERE account_id = ? ORDER BY tx_time_seconds DESC, p.tx_id DESC LIMIT ?",
        [account, RECENT_PAYMENTS],
    )
    for payment in recent:
        node = f"T_{payment['tx_id']}"
        device = payment.pop("device_id")
        g.add_node(node, kind="payment", **payment)
        g.add_edge(account, node, relation="MADE")
        if device in g:
            g.add_edge(node, device, relation="USED")


def _add_device(g: nx.MultiDiGraph, con, device: str, case_tx: int) -> list[str]:
    """Add a device and return the accounts it links, unless it is a hub."""
    accounts = [
        r["account_id"]
        for r in _rows(
            con,
            "SELECT DISTINCT account_id FROM payments WHERE device_id = ? "
            "AND account_id IS NOT NULL ORDER BY account_id",
            [device],
        )
    ]
    stats = _rows(
        con,
        "SELECT count(*) AS earlier_payments, count(f.tx_id) AS confirmed_frauds, "
        "any_value(device_name) AS device_name, any_value(browser) AS browser "
        "FROM payments p LEFT JOIN fraud_reports f USING (tx_id) "
        "WHERE device_id = ? AND p.tx_id <> ?",
        [device, case_tx],
    )[0]
    is_hub = len(accounts) > MAX_ACCOUNTS_PER_DEVICE
    g.add_node(device, kind="device", account_count=len(accounts), too_common=is_hub, **stats)
    return [] if is_hub else accounts


def build_graph(con: duckdb.DuckDBPyConnection, tx_id: int) -> nx.MultiDiGraph:
    """Build case payment -> account and devices -> other accounts on them."""
    case = _rows(
        con,
        "SELECT tx_id, amount, tx_day, product_code, account_id, device_id "
        "FROM payments WHERE tx_id = ?",
        [tx_id],
    )[0]
    account, device = case.pop("account_id"), case.pop("device_id")
    g = nx.MultiDiGraph(case=f"T_{tx_id}", account=account, device=device)

    devices = [device] if device else []
    if account:
        devices += [
            r["device_id"]
            for r in _rows(
                con,
                "SELECT device_id FROM payments WHERE account_id = ? AND device_id IS NOT NULL "
                "GROUP BY device_id ORDER BY max(tx_time_seconds) DESC, device_id LIMIT ?",
                [account, MAX_DEVICES_PER_ACCOUNT],
            )
            if r["device_id"] != device
        ]

    linked = {d: _add_device(g, con, d, tx_id) for d in devices}
    everyone = sorted({a for accounts in linked.values() for a in accounts} | {account} - {None})
    for a in everyone:
        _add_account(g, con, a, tx_id)
    for d, accounts in linked.items():
        for a in set(accounts) | ({account} if account else set()):
            g.add_edge(a, d, relation="SEEN_ON")

    g.add_node(f"T_{tx_id}", kind="payment", under_investigation=True, **case)
    if account and not g.has_edge(account, f"T_{tx_id}"):
        g.add_edge(account, f"T_{tx_id}", relation="MADE")
    if device and not g.has_edge(f"T_{tx_id}", device):
        g.add_edge(f"T_{tx_id}", device, relation="USED")
    return g


def neighbors(g: nx.MultiDiGraph, node: str) -> dict:
    """What one node is, and everything directly connected to it."""
    if node not in g:
        return {"error": f"{node} is not in this case's graph. Use an id you have been shown."}
    connected = {"accounts": [], "devices": [], "payments": []}
    for other in sorted(set(g.successors(node)) | set(g.predecessors(node))):
        facts = dict(g.nodes[other])
        connected[facts.pop("kind") + "s"].append({"id": other, **facts})
    return {"id": node, **g.nodes[node], **{k: v for k, v in connected.items() if v}}


def graph_context(g: nx.MultiDiGraph) -> dict:
    """GraphRAG step: a compact summary of the entities linked to the case."""
    account, device = g.graph["account"], g.graph["device"]
    others = [
        {"id": n, "earlier_payments": d["earlier_payments"], "confirmed_frauds": d["confirmed_frauds"]}
        for n, d in g.nodes(data=True)
        if d["kind"] == "account" and n != account
    ]
    others.sort(key=lambda a: (-a["confirmed_frauds"], -a["earlier_payments"], a["id"]))

    def describe(node):
        return {"id": node, **{k: v for k, v in g.nodes[node].items() if k != "kind"}}

    return {
        "account": describe(account) if account else None,
        "device": describe(device) if device else None,
        "devices_used_by_account": sum(d["kind"] == "device" for _, d in g.nodes(data=True)),
        "linked_account_count": len(others),
        "linked_accounts_with_confirmed_fraud": sum(a["confirmed_frauds"] > 0 for a in others),
        "top_linked_accounts": others[:5],
    }


def to_dot(g: nx.MultiDiGraph) -> str:
    """Graphviz text for the demo UI."""
    colours = {"account": "lightblue", "device": "lightyellow", "payment": "lightgrey"}
    lines = ["digraph {", "rankdir=LR; node [style=filled];"]
    for n, d in g.nodes(data=True):
        bad = d.get("confirmed_frauds") or d.get("confirmed_fraud")
        colour = "salmon" if bad else colours[d["kind"]]
        width = 3 if n == g.graph["case"] else 1
        lines.append(f'"{n}" [fillcolor={colour}, penwidth={width}];')
    lines += [f'"{a}" -> "{b}" [label="{d["relation"]}"];' for a, b, d in g.edges(data=True)]
    return "\n".join(lines + ["}"])
