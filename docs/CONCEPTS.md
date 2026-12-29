# Concepts and interview preparation

## The ideas, simply

**Function calling.** The model never runs code. It replies with a tool name and arguments,
such as `sql_query(sql="SELECT ...")`. My program runs it and sends back the result, and the
model decides what to do next. See `toolbox.py` and the loop in `agents.py`.

**Multi-agent workflow.** One job split into roles with separate prompts. The Investigator
gathers, the Analyst decides, the Reviewer checks. The benefit is that the checker did not
write the answer. The cost is more calls, so more delay and money.

**Knowledge graph.** Things are nodes and relationships are edges: account A made payment T,
which used device D. A question like "who else used this device?" becomes following an edge.

**GraphRAG.** Normal RAG fetches text that is similar in meaning. GraphRAG fetches things that
are connected. Two accounts sharing a device may have nothing similar in their text, but the
link still matters. Here, `graph_context()` summarises the neighbourhood and puts it in the prompt.

**Guardrail.** A check outside the model. The Analyst must cite an evidence id, a field and a
value for each claim. Code looks up the field and compares. No match means no claim.

**Data leakage.** Using information at test time that would not exist in real life. I avoid it
with a time split, a case sandbox with no future rows, and delayed fraud reports.

**Precision, recall and PR-AUC.** Precision: of those flagged, how many were fraud? Recall: of
all fraud, how much was caught? PR-AUC sums up the trade-off across thresholds. A random model
scores about the fraud rate, so 0.035 is the floor here.

**Faithfulness versus accuracy.** Faithful means supported by evidence. Accurate means correct.
A summary can quote every number properly and still reach the wrong verdict.

**p50 and p95 latency.** Half of the cases finish within p50. 95% finish within p95. The average
hides slow cases, and users notice slow cases.

**Ablation.** Remove one part, keep the rest, and measure the change. That shows whether the
part earns its place.

**McNemar's test.** Two setups answer the same cases. Only the cases where exactly one is right
tell them apart. If 6 favour A and 4 favour B, that could easily be luck.

**GNN message passing.** Each node starts with its own features. In every layer it collects its
neighbours' vectors, averages them, combines them with its own, and applies learned weights.
After two layers it carries information from two hops away. A payment can then look risky
because of who it is connected to.

## Six questions to prepare

**1. Why use agents if XGBoost already gives a score?**
A score does not explain itself or gather context. The agents build a case a human can check.
Quote your own table: say whether they beat XGBoost on verdicts, and be direct if they did not.

**2. How do you know the summary is not made up?**
Each claim cites a field that code checks. Then an LLM reviews the wording, and I audited a
sample by hand. Limit: the code proves the number is real, not that it is relevant.

**3. Did the graph help?**
Give the with and without numbers on the same cases, and the p-value. Mention that both setups
had the same facts through SQL, so the test is about retrieval. "Too close to call" is a good answer.

**4. How did you prevent leakage?**
Time split, per-case sandbox, 30-day label delay. Then volunteer the remaining gap: XGBoost
trained on labels without that delay.

**5. How would you run this at PayPal's scale?**
XGBoost scores everything cheaply, and agents see only the uncertain or high-value cases. The
in-memory graph becomes a graph database, and calls are cached, logged and monitored for drift.

**6. What could go wrong for a customer?**
False alarms, guilt by association through shared devices, and bias through region or email.
Mitigation: a human decides, evidence is visible, and false alarms are tracked separately.

## Practice

Explain the path of one payment through the system in 60 seconds, without notes. Then open
`guardrail.py` and explain why each of its four checks exists.
