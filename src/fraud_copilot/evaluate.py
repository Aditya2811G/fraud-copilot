"""Run the agents over the frozen cases. Safe to stop and start again.

    python -m fraud_copilot.evaluate --model gemini --dev
    python -m fraud_copilot.evaluate --model gemini --start 26
    python -m fraud_copilot.evaluate --model gemini --start 26 --no-graph
    python -m fraud_copilot.evaluate --model groq --start 26
"""

import argparse
import json
from pathlib import Path

from fraud_copilot import prompts
from fraud_copilot.agents import format_summary, investigate
from fraud_copilot.config import MODELS, Paths
from fraud_copilot.llm import LLM, QuotaExhausted
from fraud_copilot.risk_model import RiskScorer
from fraud_copilot.toolbox import CaseToolbox


def load_runs(file: Path) -> list[dict]:
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]


def run_key(run: dict) -> tuple:
    return run["model_id"], run["use_graph"], run["prompt_version"], run["tx_id"]


def run_cases(paths: Paths, llm: LLM, cases: list[dict], use_graph: bool, file: Path) -> int:
    """Run the cases that have no saved result yet. Returns how many were added."""
    done = {run_key(r) for r in load_runs(file)}
    scorer = RiskScorer(paths)
    file.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    for number, case in enumerate(cases, 1):
        tags = {
            "model": llm.name,
            "model_id": llm.spec.model_id,
            "use_graph": use_graph,
            "prompt_version": prompts.version(),
        }
        if run_key({**tags, "tx_id": case["tx_id"]}) in done:
            continue
        box = CaseToolbox(paths, scorer, case["tx_id"], use_graph)
        try:
            run = investigate(llm, box)
        except QuotaExhausted as error:
            print(f"\nDaily limit reached after {added} new cases. Run this again tomorrow.")
            print(f"  {error}")
            break
        finally:
            box.close()
        run |= tags | {"truth": case["truth"], "expected_tools": case["expected_tools"]}
        # Save after every case so that a crash loses nothing.
        with file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(run, default=str) + "\n")
        added += 1
        mark = "right" if run["verdict"] == case["truth"] else "wrong"
        print(
            f"[{number}/{len(cases)}] {case['tx_id']}: {run['verdict']} ({mark}), "
            f"{len(run['tool_calls'])} tool calls, {run['latency_seconds']:.1f}s"
        )
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--start", type=int, default=1, help="number of the first case to run")
    parser.add_argument("--limit", type=int, default=25, help="how many cases to run")
    parser.add_argument("--no-graph", action="store_true", help="ablation: remove the graph")
    parser.add_argument("--dev", action="store_true", help="use tuning cases, not test cases")
    args = parser.parse_args()

    paths = Paths()
    cases = json.loads(paths.cases.read_text())["dev" if args.dev else "test"]
    cases = cases[args.start - 1 :][: args.limit]
    file = paths.runs / ("dev.jsonl" if args.dev else "test.jsonl")
    added = run_cases(paths, LLM(args.model), cases, not args.no_graph, file)
    print(f"\n{added} new runs saved to {file}")
    if args.dev and added:
        print("\nLast case summary:\n" + format_summary(load_runs(file)[-1]))


if __name__ == "__main__":
    main()
