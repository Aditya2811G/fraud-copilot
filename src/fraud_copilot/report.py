"""Turn saved runs into tables. Every published number comes from here.

    python -m fraud_copilot.report --make-audit   # 20 claims for you to check by hand
    python -m fraud_copilot.report                # updates README, write-up and summary
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from fraud_copilot import prompts
from fraud_copilot.config import SEED, Paths
from fraud_copilot.evaluate import load_runs
from fraud_copilot.risk_model import RiskScorer
from fraud_copilot.sandbox import open_sandbox

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
AUDIT_CLAIMS = 20


def config_name(run: dict) -> str:
    return f"{run['model_id'].split('/')[-1]}, {'with' if run['use_graph'] else 'no'} graph"


def interval(correct: int, n: int) -> list[float]:
    """95% Wilson interval: the range the true accuracy plausibly lies in."""
    ci = binomtest(correct, n).proportion_ci(method="wilson")
    return [round(ci.low, 3), round(ci.high, 3)]


def verdict_metrics(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (verdict, truth). 'undecided' counts as wrong."""
    correct = sum(v == t for v, t in pairs)
    return {
        "cases": len(pairs),
        "accuracy": round(correct / len(pairs), 3),
        "accuracy_95ci": interval(correct, len(pairs)),
        "false_alarms": sum(v == "fraud" and t == "legitimate" for v, t in pairs),
        "missed_frauds": sum(v == "legitimate" and t == "fraud" for v, t in pairs),
        "undecided": sum(v == "undecided" for v, _ in pairs),
    }


def summarise(runs: list[dict]) -> dict:
    calls = [c for r in runs for c in r["tool_calls"]]
    attempted = len(calls) + sum(r["malformed_calls"] for r in runs)
    claims = [c for r in runs for c in r["claims"]]
    supported = sum(c["code_check"] == "ok" for c in claims)
    needed = used = 0
    for r in runs:
        expected = {t for t in r["expected_tools"] if r["use_graph"] or t != "graph_neighbors"}
        needed += len(expected)
        used += len(expected & {c["tool"] for c in r["tool_calls"] if c["ok"]})
    latency = [r["latency_seconds"] for r in runs]
    return {
        **verdict_metrics([(r["verdict"], r["truth"]) for r in runs]),
        "valid_tool_calls": round(sum(c["ok"] for c in calls) / max(attempted, 1), 3),
        "expected_tools_used": round(used / needed, 3),
        "claims": len(claims),
        "faithfulness_before_review": round(supported / len(claims), 3) if claims else 0.0,
        "claims_rejected": sum(c["rejected_because"] is not None for c in claims),
        "p50_seconds": round(float(np.percentile(latency, 50)), 1),
        "p95_seconds": round(float(np.percentile(latency, 95)), 1),
        "cost_per_case_usd": round(sum(r["cost_usd"] for r in runs) / len(runs), 5),
        "requests_per_case": round(sum(r["llm_requests"] for r in runs) / len(runs), 1),
    }


def compare(a: list[dict], b: list[dict]) -> dict | None:
    """McNemar's exact test on the cases both setups ran."""
    left = {r["tx_id"]: r["verdict"] == r["truth"] for r in a}
    right = {r["tx_id"]: r["verdict"] == r["truth"] for r in b}
    shared = sorted(left.keys() & right.keys())
    if not shared:
        return None
    only_a = sum(left[t] and not right[t] for t in shared)
    only_b = sum(right[t] and not left[t] for t in shared)
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return {
        "shared_cases": len(shared),
        "accuracy_a": round(sum(left[t] for t in shared) / len(shared), 3),
        "accuracy_b": round(sum(right[t] for t in shared) / len(shared), 3),
        "only_a_right": only_a,
        "only_b_right": only_b,
        "p_value": round(float(p), 3),
    }


def read_audit(paths: Paths) -> dict | None:
    file = paths.runs / "audit.csv"
    if not file.exists():
        return None
    with file.open(newline="", encoding="utf-8-sig") as f:
        answers = [row["supported_y_n"].strip().lower() for row in csv.DictReader(f)]
    marked = [a for a in answers if a in ("y", "n")]
    return {"checked": len(marked), "supported": marked.count("y")} if marked else None


def make_audit(paths: Paths, runs: list[dict]) -> Path:
    """Sample claims that survived review, for a human to judge."""
    file = paths.runs / "audit.csv"
    if file.exists():
        raise SystemExit(f"{file} already exists. Delete it first if you want a new sample.")
    kept = [(r, c) for r in runs for c in r["claims"] if c["rejected_because"] is None]
    sample = random.Random(SEED).sample(kept, min(AUDIT_CLAIMS, len(kept)))
    with file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["tx_id", "setup", "claim", "field", "evidence", "supported_y_n"])
        for run, claim in sample:
            source = json.dumps(run["evidence"][claim["evidence_id"]], default=str)
            writer.writerow(
                [run["tx_id"], config_name(run), claim["text"], claim["field"], source, ""]
            )
    return file


def history_rule(paths: Paths, tx_id: int) -> str:
    """The simplest possible check: has this account had a confirmed fraud before?

    Agents can see that fact and XGBoost cannot, so this shows how much of the
    agents' accuracy comes from that one lookup.
    """
    con = open_sandbox(paths.db, tx_id)
    try:
        found = con.execute(
            "SELECT count(*) FROM payments JOIN fraud_reports USING (tx_id) WHERE account_id = "
            "(SELECT account_id FROM payments WHERE tx_id = ?)",
            [tx_id],
        ).fetchone()[0]
    finally:
        con.close()
    return "fraud" if found else "legitimate"


def build_summary(paths: Paths, runs: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(config_name(run), []).append(run)

    scorer = RiskScorer(paths)
    truth = {r["tx_id"]: r["truth"] for r in runs}
    baseline = [
        ("fraud" if scorer.risk_score(t)["flagged"] else "legitimate", truth[t]) for t in truth
    ]
    summary = {
        "prompt_version": prompts.version(),
        "xgboost_alone": verdict_metrics(baseline),
        "history_rule": verdict_metrics([(history_rule(paths, t), truth[t]) for t in truth]),
        "setups": {name: summarise(group) for name, group in groups.items()},
        "comparisons": {},
        "human_audit": read_audit(paths),
    }
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            same_model = groups[a][0]["model_id"] == groups[b][0]["model_id"]
            same_graph = groups[a][0]["use_graph"] == groups[b][0]["use_graph"]
            if same_model or same_graph:  # change one thing at a time
                result = compare(groups[a], groups[b])
                if result:
                    summary["comparisons"][f"{a} vs {b}"] = result
    for key, name in (("xgboost_full_test", "xgb_metrics.json"), ("gnn", "gnn_metrics.json")):
        file = paths.results / name
        summary[key] = json.loads(file.read_text()) if file.exists() else None
    return summary


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def to_markdown(summary: dict) -> str:
    def accuracy(m):
        low, high = m["accuracy_95ci"]
        return f"{percent(m['accuracy'])} ({percent(low)}-{percent(high)})"

    lines = [
        "| Setup | Cases | Verdict accuracy (95% CI) | False alarms | Missed frauds | Undecided "
        "| Valid tool calls | Expected tools used | Faithfulness before review "
        "| p50 / p95 latency | Cost per case |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, key in (
        ("XGBoost alone", "xgboost_alone"),
        ("Rule: account had a confirmed fraud", "history_rule"),
    ):
        base = summary[key]
        lines.append(
            f"| {name} | {base['cases']} | {accuracy(base)} | {base['false_alarms']} "
            f"| {base['missed_frauds']} | 0 | - | - | - | - | - |"
        )
    for name, m in summary["setups"].items():
        lines.append(
            f"| {name} | {m['cases']} | {accuracy(m)} | {m['false_alarms']} | {m['missed_frauds']} "
            f"| {m['undecided']} | {percent(m['valid_tool_calls'])} "
            f"| {percent(m['expected_tools_used'])} | {percent(m['faithfulness_before_review'])} "
            f"| {m['p50_seconds']}s / {m['p95_seconds']}s | ${m['cost_per_case_usd']:.4f} |"
        )
    if len({m["cases"] for m in summary["setups"].values()}) > 1:
        lines += ["", "**Setups ran different numbers of cases.** Compare them only below."]
    if summary["comparisons"]:
        lines += ["", "Head to head on the same cases (McNemar's test):", ""]
        for name, c in summary["comparisons"].items():
            p_value = f"= {c['p_value']}" if c["p_value"] >= 0.001 else "< 0.001"
            conclusion = "a real difference" if c["p_value"] < 0.05 else "too close to call"
            lines.append(
                f"- {name}: {percent(c['accuracy_a'])} vs {percent(c['accuracy_b'])} on "
                f"{c['shared_cases']} cases, p {p_value}, {conclusion}"
            )
    audit = summary["human_audit"]
    lines += ["", f"Human audit of claims that survived review: {audit['supported']} of "
              f"{audit['checked']} supported." if audit else "Human audit: not done yet."]
    full = summary["xgboost_full_test"]
    if full:
        t = full["test"]
        lines += ["", f"XGBoost on the full test set ({t['rows']:,} payments): PR-AUC "
                  f"{t['pr_auc']}, against {t['fraud_rate']} for random guessing."]
    if summary["gnn"]:
        lines += ["", "Separate experiment on Elliptic (Bitcoin), illicit class:", "",
                  "| Model | PR-AUC | F1 |", "|---|---|---|"]
        for name, m in summary["gnn"]["models"].items():
            lines.append(f"| {name} | {m['pr_auc']} | {m['f1']} |")
    lines += ["", "Cases are half fraud, half legitimate, so this accuracy is not a real-world "
              "rate. Cost uses paid list prices. Latency excludes free-tier waiting."]
    return "\n".join(lines)


def cv_bullets(summary: dict) -> list[str]:
    name, best = max(summary["setups"].items(), key=lambda kv: kv[1]["accuracy"])
    models = len({n.split(",")[0] for n in summary["setups"]})
    return [
        "Built a 3-agent LangGraph fraud copilot with function calling, GraphRAG and a claim-checking guardrail",
        f"Tested {models} LLM(s); best got {percent(best['accuracy'])} verdicts right on {best['cases']} cases, "
        f"p95 {best['p95_seconds']}s, ${best['cost_per_case_usd']:.4f}/case",
        f"Reviewer checked {best['claims']} claims against tool output and rejected {best['claims_rejected']}; "
        f"{percent(best['faithfulness_before_review'])} matched first time",
    ]


def insert(file: Path, table: str) -> None:
    """Replace the text between the RESULTS markers."""
    if not file.exists():
        return
    text = file.read_text(encoding="utf-8")
    before, _, rest = text.partition(START)
    _, _, after = rest.partition(END)
    file.write_text(f"{before}{START}\n{table}\n{END}{after}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-audit", action="store_true")
    args = parser.parse_args()

    paths = Paths()
    everything = load_runs(paths.runs / "test.jsonl")
    runs = [r for r in everything if r["prompt_version"] == prompts.version()]
    if len(runs) < len(everything):
        print(f"Ignoring {len(everything) - len(runs)} runs made with older prompts.")
    if not runs:
        raise SystemExit("No test runs yet. Run python -m fraud_copilot.evaluate first.")
    if args.make_audit:
        print(f"Fill in the last column of {make_audit(paths, runs)} with y or n.")
        return

    summary = build_summary(paths, runs)
    table = to_markdown(summary)
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "summary.json").write_text(json.dumps(summary, indent=2))
    bullets = "\n".join(f"- {b} ({len(b)} characters)" for b in cv_bullets(summary))
    (paths.results / "return_summary.md").write_text(
        f"# Return summary\n\n{table}\n\n## CV bullets\n\n{bullets}\n", encoding="utf-8"
    )
    insert(paths.root / "README.md", table)
    insert(paths.root / "docs" / "WRITEUP.md", table)
    print(table + "\n\n" + bullets)


if __name__ == "__main__":
    main()
