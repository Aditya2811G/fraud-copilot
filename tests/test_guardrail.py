import json

import pytest

from fraud_copilot.guardrail import Claim, check_claim, list_facts, lookup

EVIDENCE = {
    "E1": {"tool": "risk_score", "args": {"tx_id": 77}, "result": {"score": 0.8734, "flagged": True}},
    "E2": {
        "tool": "sql_query",
        "args": {},
        "result": {"rows": [{"n": 3, "total": 1250.5, "browser": "chrome 63.0", "x": None}]},
    },
}


def claim(text, evidence_id, field, value):
    return Claim(text=text, evidence_id=evidence_id, field=field, value=value)


@pytest.mark.parametrize(
    "good",
    [
        claim("The model scores payment 77 at 0.87.", "E1", "score", 0.87),
        claim("The model gives an 87% score.", "E1", "score", 0.8734),
        claim("The payment was flagged.", "E1", "flagged", True),
        claim("The account made 3 payments totalling $1,250.50.", "E2", "rows[0].total", "1,250.5"),
        claim("It used Chrome 63.0.", "E2", "rows.0.browser", "Chrome 63.0"),
        claim("Account A_12ab34 has 3 payments.", "E2", "rows[0].n", 3),
    ],
)
def test_supported_claims_pass(good):
    assert check_claim(good, EVIDENCE) is None


@pytest.mark.parametrize(
    "bad, reason",
    [
        (claim("Score is 0.87.", "E9", "score", 0.87), "does not exist"),
        (claim("Score is 0.87.", "E1", "scores", 0.87), "is not in"),
        (claim("Score is 0.99.", "E1", "score", 0.99), "evidence says"),
        (claim("The account made 5 payments.", "E2", "rows[0].n", 3), "number 5"),
        (claim("There were rows.", "E2", "rows", 3), "single value"),
        (claim("No such row.", "E2", "rows[4].n", 3), "is not in"),
    ],
)
def test_unsupported_claims_fail_with_a_reason(bad, reason):
    assert reason in check_claim(bad, EVIDENCE)


def test_lookup_reads_nested_values():
    assert lookup(EVIDENCE["E2"]["result"], "rows[0].n") == 3


def test_claim_may_compare_with_the_payment_itself():
    evidence = {
        "E1": {"tool": "case_facts", "args": {}, "result": {"amount": 196.0}},
        "E2": {"tool": "graph_context", "args": {}, "result": {"largest": 141.0}},
    }
    good = claim("The amount of 196.0 exceeds the earlier maximum of 141.0.", "E2", "largest", 141)
    invented = claim("Far above the usual amounts under 60.", "E2", "largest", 141)
    assert check_claim(good, evidence) is None
    assert "number 60" in check_claim(invented, evidence)


@pytest.mark.parametrize("field", ["score", "result.score", "rows[0].score", "result.rows[0].score"])
def test_harmless_prefix_is_forgiven(field):
    assert check_claim(claim("Score is 0.8734.", "E1", field, 0.8734), EVIDENCE) is None
    assert "evidence says" in check_claim(claim("Score is high.", "E1", field, 0.5), EVIDENCE)


def test_copied_example_and_misspelled_field_still_fail():
    assert "is not in" in check_claim(claim("Score 0.87.", "E1", "rows[0].total", 12), EVIDENCE)
    assert "is not in" in check_claim(claim("Score 0.87.", "E1", "rows[0].scoer", 0.87), EVIDENCE)


def test_every_listed_fact_can_be_cited():
    block = None
    checked = 0
    for line in list_facts(EVIDENCE).splitlines():
        if " from " in line:
            block = line.split()[0]
        elif " = " in line:
            field, value = line.split(" = ", 1)
            stated = json.loads(value)
            assert check_claim(claim("As listed.", block, field, stated), EVIDENCE) is None
            checked += 1
    assert checked == 6
