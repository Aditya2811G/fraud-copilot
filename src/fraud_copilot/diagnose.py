"""Show why cases ended up undecided. Reads saved runs only; makes no API calls.

    python -m fraud_copilot.diagnose --dev    # practice cases
    python -m fraud_copilot.diagnose          # test cases
"""

import argparse
import re
from collections import Counter

from fraud_copilot import prompts
from fraud_copilot.config import Paths
from fraud_copilot.evaluate import load_runs
from fraud_copilot.report import config_name


def reason_kind(reason: str | None) -> str:
    """Group rejection reasons that differ only in their details."""
    if reason is None:
        return "accepted"
    for pattern, kind in (
        (r"^wording: ", "wording rejected by the LLM"),
        (r"does not exist$", "evidence id does not exist"),
        (r"^field .* is not in ", "field path not found"),
        (r"is not a single value$", "field is not a single value"),
        (r"^stated ", "value does not match"),
        (r"^number ", "number in the text not in the evidence"),
    ):
        if re.search(pattern, reason):
            return kind
    return "other"


def describe(runs: list[dict]) -> str:
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(config_name(run), []).append(run)
    lines = []
    for name, group in groups.items():
        undecided = [r for r in group if r["verdict"] == "undecided"]
        empty = sum(not r["claims"] for r in undecided)
        lines += [
            f"=== {name}: {len(group)} cases, {len(undecided)} undecided ===",
            f"  no valid answer from the Analyst: {empty}",
            f"  every claim rejected: {len(undecided) - empty}",
            "  all claims in this setup:",
        ]
        kinds = Counter(reason_kind(c["rejected_because"]) for r in group for c in r["claims"])
        lines += [f"    {count:3d}  {kind}" for kind, count in kinds.most_common()]
        for run in undecided:
            lines.append(f"  -- {run['tx_id']}")
            for c in run["claims"]:
                lines.append(
                    f"     {c['text']}\n       cites {c['evidence_id']} | {c['field']} | "
                    f"{c['value']!r}\n       rejected: {c['rejected_because']}"
                )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    file = Paths().runs / ("dev.jsonl" if parser.parse_args().dev else "test.jsonl")
    current = [r for r in load_runs(file) if r["prompt_version"] == prompts.version()]
    print(describe(current) or f"No runs in {file} with the current prompts yet.")
