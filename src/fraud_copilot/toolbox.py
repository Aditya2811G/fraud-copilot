"""The three tools the Investigator can call, plus a numbered evidence log."""

import json
import time

from langchain_core.tools import tool

from fraud_copilot.config import Paths
from fraud_copilot.graph import build_graph, graph_context, neighbors
from fraud_copilot.risk_model import RiskScorer
from fraud_copilot.sandbox import SCHEMA, open_sandbox, run_query


class CaseToolbox:
    """Tools for one case. Every result is stored as evidence E1, E2, ..."""

    def __init__(self, paths: Paths, scorer: RiskScorer, tx_id: int, use_graph: bool):
        self.tx_id = tx_id
        self.use_graph = use_graph
        self.con = open_sandbox(paths.db, tx_id)
        self.scorer = scorer
        self.evidence: dict[str, dict] = {}
        self.calls: list[dict] = []
        self.seconds = 0.0

        facts = run_query(self.con, f"SELECT * FROM payments WHERE tx_id = {int(tx_id)}")
        self._record("case_facts", {}, facts["rows"][0])
        self.graph = None
        if use_graph:
            start = time.perf_counter()
            self.graph = build_graph(self.con, tx_id)
            self._record("graph_context", {}, graph_context(self.graph))
            self.seconds += time.perf_counter() - start
        self.tools = self._make_tools()

    def _record(self, name: str, args: dict, result: dict) -> str:
        evidence_id = f"E{len(self.evidence) + 1}"
        self.evidence[evidence_id] = {"tool": name, "args": args, "result": result}
        return evidence_id

    def _make_tools(self) -> list:
        # The docstrings are sent to the model, so they are part of the prompt.
        @tool
        def risk_score(tx_id: int) -> dict:
            """Fraud score from the XGBoost model for the payment under investigation.
            Returns the score, a percentile and the features that moved it most."""
            if tx_id != self.tx_id:
                return {"error": f"Only the payment under investigation ({self.tx_id}) can be scored."}
            return self.scorer.risk_score(tx_id)

        @tool
        def sql_query(sql: str) -> dict:
            """Run one read-only DuckDB SELECT over past payments."""
            return run_query(self.con, sql)

        @tool
        def graph_neighbors(node_id: str) -> dict:
            """List what is directly connected to an account (A_...), device (D_...)
            or payment (T_...) in the case graph, with confirmed fraud counts."""
            return neighbors(self.graph, node_id)

        sql_query.description += f" At most 20 rows are returned. Tables:\n{SCHEMA}"
        tools = [risk_score, sql_query]
        return tools + [graph_neighbors] if self.use_graph else tools

    def run(self, name: str, args: dict) -> str:
        """Run a tool the model asked for. Errors go back to the model as text."""
        start = time.perf_counter()
        chosen = {t.name: t for t in self.tools}.get(name)
        if chosen is None:
            result = {"error": f"unknown tool {name}"}
        else:
            try:
                result = chosen.invoke(args)
            except Exception as error:  # bad arguments from the model
                result = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
        self.seconds += time.perf_counter() - start

        ok = "error" not in result
        self.calls.append({"tool": name, "args": args, "ok": ok})
        if not ok:
            return json.dumps(result)
        evidence_id = self._record(name, args, result)
        return json.dumps({"evidence_id": evidence_id, "result": result}, default=str)

    def close(self) -> None:
        self.con.close()


def expected_tools(paths: Paths, tx_id: int) -> list[str]:
    """Tools a careful investigator should use: the graph only if links exist."""
    con = open_sandbox(paths.db, tx_id)
    try:
        linked = graph_context(build_graph(con, tx_id))["linked_account_count"] > 0
    finally:
        con.close()
    return ["risk_score", "sql_query"] + (["graph_neighbors"] if linked else [])
