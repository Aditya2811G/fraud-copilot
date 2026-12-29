"""Pick and freeze the evaluation cases.

Run: python -m fraud_copilot.cases
"""

import json

import duckdb

from fraud_copilot.config import DEV_CASES, EVAL_CASES, SEED, Paths
from fraud_copilot.toolbox import expected_tools


def pick(con: duckdb.DuckDBPyConnection, split: str, count: int) -> list[dict]:
    """Rotate through fraud/legitimate and with/without a device.

    Within each group the order is a fixed random shuffle. Model scores are not
    consulted, so the cases cannot be cherry-picked. Any prefix is balanced.
    """
    rows = con.execute(
        """
        SELECT tx_id, is_fraud FROM (
            SELECT tx_id, is_fraud, device_id IS NOT NULL AS has_device,
                   row_number() OVER (PARTITION BY is_fraud, device_id IS NOT NULL
                                      ORDER BY md5(tx_id || '-' || ?)) AS place
            FROM transactions JOIN labels USING (tx_id) JOIN splits USING (tx_id)
            WHERE split = ? AND account_id IS NOT NULL
        ) ORDER BY place, has_device DESC, is_fraud DESC LIMIT ?
        """,
        [SEED, split, count],
    ).fetchall()
    return [{"tx_id": t, "truth": "fraud" if f else "legitimate"} for t, f in rows]


def main(paths: Paths = Paths()) -> None:
    if paths.cases.exists():
        print(f"{paths.cases} already exists. Delete it only if you will redo every run.")
        return
    with duckdb.connect(str(paths.db), read_only=True) as con:
        cases = {"dev": pick(con, "validation", DEV_CASES), "test": pick(con, "test", EVAL_CASES)}
    for group in cases.values():
        for case in group:
            case["expected_tools"] = expected_tools(paths, case["tx_id"])
    paths.cases.write_text(json.dumps(cases, indent=2))
    test = cases["test"]
    print(f"Saved {len(cases['dev'])} dev and {len(test)} test cases to {paths.cases}")
    print("  fraud:", sum(c["truth"] == "fraud" for c in test))
    print("  with linked accounts:", sum("graph_neighbors" in c["expected_tools"] for c in test))


if __name__ == "__main__":
    main()
