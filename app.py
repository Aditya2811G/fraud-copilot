"""Demo UI (optional). Run: streamlit run app.py"""

import json

import streamlit as st

from fraud_copilot.agents import investigate
from fraud_copilot.config import MODELS, Paths
from fraud_copilot.graph import to_dot
from fraud_copilot.llm import LLM, QuotaExhausted
from fraud_copilot.risk_model import RiskScorer
from fraud_copilot.toolbox import CaseToolbox

paths = Paths()
st.set_page_config(page_title="Fraud Investigation Copilot", layout="wide")
st.title("Fraud Investigation Copilot")
st.caption("Suggests a verdict with evidence. A human makes the decision.")

if not paths.cases.exists():
    st.error("No cases found. Run python -m fraud_copilot.cases first.")
    st.stop()

# Demo on tuning cases, so the test cases stay unseen.
cases = json.loads(paths.cases.read_text())["dev"]
tx_id = st.sidebar.selectbox("Payment", [c["tx_id"] for c in cases])
model = st.sidebar.selectbox("Model", list(MODELS))
use_graph = st.sidebar.toggle("Use the graph", value=True)

if st.sidebar.button("Investigate", type="primary"):
    box = CaseToolbox(paths, RiskScorer(paths), tx_id, use_graph)
    try:
        with st.spinner("Investigating. Free-tier pacing makes this slower than normal."):
            run = investigate(LLM(model), box)
        st.session_state["result"] = (run, to_dot(box.graph) if box.graph else None)
    except QuotaExhausted:
        st.error("The free daily limit for this model is used up. Try another model.")
    finally:
        box.close()

if "result" in st.session_state:
    run, dot = st.session_state["result"]
    a, b, c, d = st.columns(4)
    a.metric("Suggested verdict", run["verdict"])
    b.metric("Tool calls", len(run["tool_calls"]))
    c.metric("Model and tool time", f"{run['latency_seconds']:.1f}s")
    d.metric("Cost at list price", f"${run['cost_usd']:.4f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Claims")
        for claim in run["claims"]:
            if claim["rejected_because"]:
                st.error(f"Rejected: {claim['text']}\n\nReason: {claim['rejected_because']}")
            else:
                st.success(f"{claim['text']}\n\nSource: {claim['evidence_id']}, {claim['field']}")
    with right:
        st.subheader("Case graph")
        if dot:
            st.graphviz_chart(dot)
            st.caption("Red: linked to confirmed fraud. Thick border: this payment.")
        else:
            st.write("The graph is switched off.")
    with st.expander("All evidence"):
        st.json(run["evidence"])
