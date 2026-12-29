"""The full workflow with a scripted stand-in for the LLM. No API key needed."""

import csv
import json

import pytest
from langchain_core.messages import AIMessage

from fraud_copilot import cases as cases_module
from fraud_copilot import report
from fraud_copilot.agents import format_summary, investigate
from fraud_copilot.diagnose import describe
from fraud_copilot.evaluate import load_runs, run_cases
from fraud_copilot.llm import LLM, QuotaExhausted, retry_delay
from fraud_copilot.risk_model import RiskScorer
from fraud_copilot.toolbox import CaseToolbox

USAGE = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}


def say(content="", calls=()):
    tool_calls = [{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)]
    return AIMessage(content=content, tool_calls=tool_calls, usage_metadata=USAGE)


class ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_llm(replies):
    return LLM("groq", chat=ScriptedChat(replies), sleep=lambda s: None)


def script(tx_id, verdict="fraud"):
    """One good case: three tool calls, one true claim, one false claim."""
    analyst = {
        "verdict": verdict,
        "confidence": 0.8,
        "claims": [
            {"text": "The payment id is confirmed.", "evidence_id": "E1", "field": "tx_id", "value": tx_id},
            {"text": "It made 987654 payments.", "evidence_id": "E1", "field": "tx_id", "value": tx_id},
        ],
    }
    return [
        say(calls=[
            ("risk_score", {"tx_id": tx_id}),
            ("sql_query", {"sql": "SELECT count(*) AS n FROM payments"}),
            ("graph_neighbors", {"node_id": f"T_{tx_id}"}),
        ]),
        say("Looks unusual."),
        say("```json\n" + json.dumps(analyst) + "\n```"),
        say('{"rejected": []}'),
    ]


@pytest.fixture
def frozen(built):
    paths = built[0]
    cases_module.main(paths)
    return paths, json.loads(paths.cases.read_text())


def run_one(paths, replies, tx_id=4900, use_graph=True):
    box = CaseToolbox(paths, RiskScorer(paths), tx_id, use_graph)
    try:
        return investigate(make_llm(replies), box)
    finally:
        box.close()


def test_false_claim_is_rejected_and_true_claim_kept(built):
    run = run_one(built[0], script(4900))
    assert run["verdict"] == "fraud"
    assert [c["rejected_because"] is None for c in run["claims"]] == [True, False]
    assert [c["ok"] for c in run["tool_calls"]] == [True, True, True]
    assert list(run["evidence"]) == ["E1", "E2", "E3", "E4", "E5"]
    assert run["llm_requests"] == 4
    assert run["cost_usd"] == pytest.approx((4000 * 0.33 + 400 * 0.71) / 1e6)
    evidence_part = format_summary(run).split("Rejected")[0]
    assert "987654" not in evidence_part


def test_reviewer_llm_can_reject_wording(built):
    replies = script(4900)
    replies[-1] = say('{"rejected": [{"claim": 0, "reason": "says too much"}]}')
    run = run_one(built[0], replies)
    assert run["verdict"] == "undecided"  # nothing survived
    assert "says too much" in run["claims"][0]["rejected_because"]


def test_no_graph_run_has_no_graph_tool_or_context(built):
    run = run_one(built[0], script(4900), use_graph=False)
    assert "graph_context" not in {e["tool"] for e in run["evidence"].values()}
    assert run["tool_calls"][2]["ok"] is False


def test_bad_json_gets_one_repair_then_undecided(built):
    repaired = script(4900)
    repaired.insert(2, say("not json"))
    assert run_one(built[0], repaired)["verdict"] == "fraud"
    hopeless = script(4900)[:2] + [say("no"), say("still no")]
    assert run_one(built[0], hopeless)["verdict"] == "undecided"


def test_endless_tool_calls_are_cut_off(built):
    loop = [say(calls=[("sql_query", {"sql": "SELECT 1 AS a"})]) for _ in range(4)]
    run = run_one(built[0], loop + script(4900)[2:])
    assert len(run["tool_calls"]) == 4


def test_bad_tool_arguments_become_an_error_not_a_crash(built):
    replies = script(4900)
    replies[0] = say(calls=[("risk_score", {"wrong": 1}), ("nonsense", {}), ("risk_score", {"tx_id": 1})])
    assert [c["ok"] for c in run_one(built[0], replies)["tool_calls"]] == [False] * 3


def test_a_case_the_model_cannot_finish_is_undecided(built):
    broken = [Exception("400 tool_use_failed")] * 3
    run = run_one(built[0], broken)
    assert (run["verdict"], run["malformed_calls"]) == ("undecided", 3)
    assert run_one(built[0], [Exception("413 Request too large")])["verdict"] == "undecided"


def test_one_unparseable_reply_is_retried(built):
    replies = [Exception("400 'code': 'output_parse_failed'")] + script(4900)
    run = run_one(built[0], replies)
    assert (run["verdict"], run["malformed_calls"]) == ("fraud", 1)


def test_diagnose_explains_undecided_cases(built):
    replies = script(4900)
    replies[-1] = say('{"rejected": [{"claim": 0, "reason": "says too much"}]}')
    tags = {"model_id": "m", "use_graph": True}
    no_answer = run_one(built[0], script(4900)[:2] + [say("no"), say("no")])
    text = describe([run_one(built[0], replies) | tags, no_answer | tags])
    assert "2 undecided" in text
    assert "no valid answer from the Analyst: 1" in text
    assert "1  wording rejected by the LLM" in text
    assert "1  number in the text not in the evidence" in text


def test_retries_and_daily_limit():
    llm = make_llm([Exception("429 too many tokens per minute"), say("ok")])
    assert llm.invoke([]).content == "ok"
    assert llm.requests == 1
    with pytest.raises(QuotaExhausted):
        make_llm([Exception("429 limit reached: requests per day (RPD)")]).invoke([])
    assert retry_delay(Exception("401 bad key"), 1) is None


def test_cases_are_balanced_and_from_the_right_split(frozen):
    _, cases = frozen
    assert len(cases["test"]) == 50
    assert sum(c["truth"] == "fraud" for c in cases["test"]) == 25
    assert sum(c["truth"] == "fraud" for c in cases["test"][:25]) in (12, 13)
    assert not {c["tx_id"] for c in cases["dev"]} & {c["tx_id"] for c in cases["test"]}


def test_history_rule_uses_only_reports_visible_at_the_time(built):
    paths = built[0]
    # Payments 1000 and 1001 share an account, and no report is 30 days old yet.
    assert report.history_rule(paths, 1001) == "legitimate"


def test_eval_resumes_after_quota_and_report_adds_up(frozen, tmp_path):
    paths, cases = frozen
    chosen = cases["test"][:4]
    file = paths.runs / "test.jsonl"
    file.unlink(missing_ok=True)
    quota = Exception("429 tokens per day (TPD)")

    first = [r for c in chosen[:2] for r in script(c["tx_id"])] + [quota]
    assert run_cases(paths, make_llm(first), chosen, True, file) == 2
    rest = [r for c in chosen[2:] for r in script(c["tx_id"])]
    assert run_cases(paths, make_llm(rest), chosen, True, file) == 2
    assert run_cases(paths, make_llm([]), chosen, True, file) == 0

    # The script always says fraud, and half of these four cases are fraud.
    ablation = [r for c in chosen for r in script(c["tx_id"], c["truth"])]
    run_cases(paths, make_llm(ablation), chosen, False, file)

    runs = load_runs(file)
    summary = report.build_summary(paths, runs)
    assert summary["history_rule"]["cases"] == 4
    assert "Rule: account" in report.to_markdown(summary)
    with_graph = summary["setups"]["gpt-oss-120b, with graph"]
    assert with_graph["accuracy"] == 0.5
    assert with_graph["false_alarms"] == 2
    assert with_graph["faithfulness_before_review"] == 0.5
    comparison = next(iter(summary["comparisons"].values()))
    assert (comparison["only_a_right"], comparison["only_b_right"]) == (0, 2)
    assert comparison["p_value"] == 0.5

    readme = tmp_path / "README.md"
    readme.write_text(f"top\n{report.START}\nold\n{report.END}\nbottom")
    report.insert(readme, report.to_markdown(summary))
    text = readme.read_text()
    assert "old" not in text and text.startswith("top") and text.endswith("bottom")
    assert all(len(b) < 120 for b in report.cv_bullets(summary))

    audit = report.make_audit(paths, runs)
    assert report.read_audit(paths) is None  # nothing marked yet
    rows = list(csv.reader(audit.open(newline="", encoding="utf-8-sig")))
    for row, answer in zip(rows[1:], ["y", "y", "n"]):
        row[-1] = answer
    with audit.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    assert report.read_audit(paths) == {"checked": 3, "supported": 2}
    audit.unlink()
