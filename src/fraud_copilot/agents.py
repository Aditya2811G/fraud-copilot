"""The LangGraph workflow: Investigator <-> tools, then Analyst, then Reviewer."""

import json
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ValidationError

from fraud_copilot import prompts
from fraud_copilot.config import MAX_INVESTIGATOR_TURNS
from fraud_copilot.guardrail import Report, check_claim, list_facts
from fraud_copilot.llm import LLM, CaseFailed, text_of
from fraud_copilot.toolbox import CaseToolbox


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    turns: int
    report: Report | None
    outcome: dict


class Rejection(BaseModel):
    claim: int
    reason: str = ""


class Review(BaseModel):
    rejected: list[Rejection] = []


def ask_json(llm: LLM, messages: list, schema: type[BaseModel]):
    """Ask for JSON and validate it, with one chance to repair. None if both fail."""
    for _ in range(2):
        reply = llm.invoke(messages)
        text = text_of(reply)
        found = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            return schema.model_validate_json(found.group(0) if found else text)
        except ValidationError as error:
            fix = prompts.REPAIR.format(error=str(error)[:500])
            messages = messages + [reply, HumanMessage(fix)]
    return None


def build_app(llm: LLM, box: CaseToolbox):
    def investigator(state: State) -> dict:
        reply = llm.invoke(state["messages"], box.tools)
        return {"messages": [reply], "turns": state.get("turns", 0) + 1}

    def tools(state: State) -> dict:
        return {
            "messages": [
                ToolMessage(box.run(call["name"], call["args"]), tool_call_id=call["id"])
                for call in state["messages"][-1].tool_calls
            ]
        }

    def wants_tools(state: State) -> str:
        return "tools" if state["messages"][-1].tool_calls else "analyst"

    def has_turns_left(state: State) -> str:
        return "investigator" if state["turns"] < MAX_INVESTIGATOR_TURNS else "analyst"

    def analyst(state: State) -> dict:
        last = state["messages"][-1]
        notes = text_of(last) if isinstance(last, AIMessage) else "(ran out of turns)"
        request = (
            f"Payment under investigation: {box.tx_id}\n"
            f"Evidence:\n{list_facts(box.evidence)}\n\n"
            f"Investigator's notes (not evidence, do not cite):\n{notes}"
        )
        messages = [SystemMessage(prompts.ANALYST), HumanMessage(request)]
        return {"report": ask_json(llm, messages, Report)}

    def reviewer(state: State) -> dict:
        return {"outcome": review(llm, state["report"], box.evidence)}

    flow = StateGraph(State)
    flow.add_node("investigator", investigator)
    flow.add_node("tools", tools)
    flow.add_node("analyst", analyst)
    flow.add_node("reviewer", reviewer)
    flow.add_edge(START, "investigator")
    flow.add_conditional_edges("investigator", wants_tools, ["tools", "analyst"])
    flow.add_conditional_edges("tools", has_turns_left, ["investigator", "analyst"])
    flow.add_edge("analyst", "reviewer")
    flow.add_edge("reviewer", END)
    return flow.compile()


def review(llm: LLM, report: Report | None, evidence: dict) -> dict:
    """Code checks the facts, then the LLM checks the wording of what is left."""
    if report is None:
        return {"verdict": "undecided", "confidence": 0.0, "claims": [], "review_failed": False}

    claims = []
    for claim in report.claims:
        problem = check_claim(claim, evidence)
        claims.append(
            {**claim.model_dump(), "code_check": problem or "ok", "rejected_because": problem}
        )

    passed = [i for i, c in enumerate(claims) if c["rejected_because"] is None]
    review_failed = False
    if passed:
        listing = [
            {
                "claim": i,
                "text": claims[i]["text"],
                "field": claims[i]["field"],
                "value": claims[i]["value"],
                "source": evidence[claims[i]["evidence_id"]],
            }
            for i in passed
        ]
        request = HumanMessage(json.dumps(listing, default=str))
        result = ask_json(llm, [SystemMessage(prompts.REVIEWER), request], Review)
        review_failed = result is None
        for rejection in result.rejected if result else []:
            if rejection.claim in passed:
                claims[rejection.claim]["rejected_because"] = "wording: " + rejection.reason

    kept = any(c["rejected_because"] is None for c in claims)
    return {
        # A verdict with no surviving evidence is not a verdict.
        "verdict": report.verdict if kept else "undecided",
        "confidence": report.confidence,
        "claims": claims,
        "review_failed": review_failed,
    }


def investigate(llm: LLM, box: CaseToolbox) -> dict:
    """Run the whole workflow for one case and return everything worth logging."""
    llm.reset()
    system = prompts.INVESTIGATOR.format(
        graph_step=prompts.GRAPH_STEP if box.use_graph else "",
        score_meaning=prompts.SCORE_MEANING,
    )
    start = f"Investigate payment {box.tx_id}. Known so far:\n" + json.dumps(
        box.evidence, default=str
    )
    messages = [SystemMessage(system), HumanMessage(start)]
    try:
        state = build_app(llm, box).invoke({"messages": messages}, {"recursion_limit": 30})
        outcome = state["outcome"]
    except CaseFailed as error:
        print(f"    case {box.tx_id} failed: {error}")
        outcome = review(llm, None, box.evidence)
    return {
        **outcome,
        "tx_id": box.tx_id,
        "tool_calls": box.calls,
        "malformed_calls": llm.malformed_calls,
        "evidence": box.evidence,
        "latency_seconds": round(llm.seconds + box.seconds, 3),
        "llm_requests": llm.requests,
        "input_tokens": llm.input_tokens,
        "output_tokens": llm.output_tokens,
        "cost_usd": llm.cost,
    }


def format_summary(run: dict) -> str:
    """The case summary a human reads. Built only from claims that survived."""
    lines = [
        f"Payment {run['tx_id']}: suggested verdict {run['verdict'].upper()} "
        f"(model's own confidence {run['confidence']:.2f})",
        "Evidence:",
    ]
    lines += [
        f"  - {c['text']} [{c['evidence_id']}: {c['field']}]"
        for c in run["claims"]
        if c["rejected_because"] is None
    ] or ["  - none survived review"]
    rejected = [c for c in run["claims"] if c["rejected_because"]]
    if rejected:
        lines.append("Rejected by the Reviewer:")
        lines += [f"  - {c['text']} ({c['rejected_because']})" for c in rejected]
    if run["review_failed"]:
        lines.append("Warning: the wording review failed. Check each claim yourself.")
    lines.append("This is advice for a human investigator. Do not block anyone on it alone.")
    return "\n".join(lines)
