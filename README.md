# Agentic Fraud Investigation Copilot

Three LLM agents investigate a payment using SQL, a knowledge graph and a fraud
model. A Reviewer throws out any claim the evidence does not support. The output
is a suggested verdict with cited evidence, for a human to decide on.

## Results

<!-- RESULTS:START -->
| Setup | Cases | Verdict accuracy (95% CI) | False alarms | Missed frauds | Undecided | Valid tool calls | Expected tools used | Faithfulness before review | p50 / p95 latency | Cost per case |
|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost alone | 25 | 68% (48%-83%) | 0 | 8 | 0 | - | - | - | - | - |
| Rule: account had a confirmed fraud | 25 | 64% (44%-80%) | 0 | 9 | 0 | - | - | - | - | - |
| gemini-3.5-flash-lite, with graph | 25 | 72% (52%-86%) | 0 | 7 | 0 | 100% | 100% | 90% | 7.5s / 16.4s | $0.0030 |
| gemini-3.5-flash-lite, no graph | 25 | 72% (52%-86%) | 1 | 6 | 0 | 100% | 100% | 94% | 8.5s / 34.5s | $0.0031 |
| gpt-oss-120b, with graph | 5 | 60% (23%-88%) | 0 | 2 | 0 | 100% | 92% | 96% | 5.4s / 8.1s | $0.0029 |
| gpt-oss-20b, with graph | 16 | 75% (50%-90%) | 0 | 4 | 0 | 69% | 100% | 90% | 4.2s / 5.2s | $0.0014 |

**Setups ran different numbers of cases.** Compare them only below.

Head to head on the same cases (McNemar's test):

- gemini-3.5-flash-lite, with graph vs gemini-3.5-flash-lite, no graph: 72% vs 72% on 25 cases, p = 1.0, too close to call
- gemini-3.5-flash-lite, with graph vs gpt-oss-120b, with graph: 60% vs 60% on 5 cases, p = 1.0, too close to call
- gemini-3.5-flash-lite, with graph vs gpt-oss-20b, with graph: 75% vs 75% on 16 cases, p = 1.0, too close to call
- gpt-oss-120b, with graph vs gpt-oss-20b, with graph: 60% vs 60% on 5 cases, p = 1.0, too close to call

Human audit: not done yet.

XGBoost on the full test set (118,108 payments): PR-AUC 0.5066, against 0.03441 for random guessing.

Cases are half fraud, half legitimate, so this accuracy is not a real-world rate. Cost uses paid list prices. Latency excludes free-tier waiting.
<!-- RESULTS:END -->

## How it works

```mermaid
flowchart LR
    P[Payment] --> S[(Case sandbox<br/>past data only)]
    S --> G[Knowledge graph<br/>NetworkX]
    G -- GraphRAG context --> I[Investigator]
    I <-- function calls --> T[sql_query<br/>graph_neighbors<br/>risk_score]
    S --> T
    X[XGBoost] --> T
    T --> E[(Evidence log<br/>E1, E2, ...)]
    E --> A[Analyst<br/>verdict and claims]
    A --> R[Reviewer<br/>code check, then LLM check]
    R --> H[Human investigator]
```

| Part | File |
|---|---|
| Load data, split by time | `data.py` |
| XGBoost and `risk_score` | `risk_model.py` |
| Per-case database holding only past data | `sandbox.py` |
| Knowledge graph and GraphRAG context | `graph.py` |
| Tools and evidence log | `toolbox.py` |
| Agents (LangGraph) | `agents.py`, `prompts.py` |
| Claim checker | `guardrail.py` |
| Cases, eval runner, metrics | `cases.py`, `evaluate.py`, `report.py` |
| Optional: demo UI, GNN | `app.py`, `gnn_elliptic.py` |

## Reproduce

Needs Python 3.10 or newer. No GPU.

### 1. Install

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Mac / Linux
    pip install -e ".[dev]"
    pytest

On a Mac, XGBoost also needs `brew install libomp`.

### 2. Get the data

Join https://www.kaggle.com/competitions/ieee-fraud-detection, accept the rules, and
put `train_transaction.csv` and `train_identity.csv` (zipped is fine) in `data/raw/`.
Check that the rules allow your use, including sending rows to an LLM provider.

### 3. Build the database, model and cases

    python -m fraud_copilot.data
    python -m fraud_copilot.risk_model
    python -m fraud_copilot.cases

`data` should report 590,540 rows, 20,663 frauds and `matches_published_size: true`.

### 4. Add API keys

Copy `.env.example` to `.env` and fill in your Groq and Google AI Studio keys.

### 5. Tune on the dev cases

    python -m fraud_copilot.evaluate --model gemini --dev --limit 8
    python -m fraud_copilot.evaluate --model groq --dev --limit 8
    python -m fraud_copilot.diagnose --dev

Change prompts only at this stage. Editing `prompts.py` later starts a new set of runs.

### 6. Run the evaluation

    python -m fraud_copilot.evaluate --model gemini --start 26
    python -m fraud_copilot.evaluate --model gemini --start 26 --no-graph
    python -m fraud_copilot.evaluate --model groq --start 26

If the daily free limit stops a run, use the same command the next day. It continues
where it stopped.

**Why it starts at case 26.** A first run on cases 1 to 25 exposed a citation problem: the
Analyst copied the example field from its prompt, and the checker rejected true claims whose
address had a harmless prefix. After fixing both, cases 1 to 25 count as practice and only
cases 26 to 50, which no model had seen, are reported.

### 7. Audit and report

    python -m fraud_copilot.report --make-audit
    python -m fraud_copilot.report

Mark each claim in `runs/audit.csv` with y or n between the two commands.

### Optional extras

    pip install -e ".[ui]"
    streamlit run app.py

    pip install -e ".[gnn]"                  # Colab is easiest
    python -m fraud_copilot.gnn_elliptic     # needs Elliptic CSVs in data/elliptic/

## What the metrics mean

- **Verdict accuracy:** share of cases where the verdict matches the label. "Undecided" is wrong.
- **Valid tool calls:** share of calls that had a real tool, valid arguments and no error.
- **Expected tools used:** each case needs `risk_score` and `sql_query`, plus
  `graph_neighbors` if linked accounts exist and the graph is on.
- **Faithfulness before review:** share of the Analyst's claims whose cited value matches
  the tool output. After review it is 100% by design, so a human audit is reported instead.
- **p50 / p95 latency:** model time plus tool time, without rate-limit waits or retries.
  With 25 cases, p95 is close to the slowest case.
- **Cost:** tokens multiplied by paid list price.

## Design decisions

- **No future data.** Each case gets its own database with only earlier payments. Fraud
  reports appear 30 days after the payment, because real reports arrive late.
- **A fair ablation.** Both setups can query the same facts by SQL. The test asks whether
  graph retrieval adds anything beyond that.
- **XGBoost alone is in the table.** If the agents do not beat it, the table shows it.
- **A one-line rule is in the table too:** "fraud if the account had a confirmed fraud before".
  Agents can look that up and XGBoost cannot, so it shows whether they add anything more.
- **Common devices are not followed.** A device shared by more than 20 accounts proves nothing.
- **Cases are picked at random** within four groups (fraud or not, device or not), without
  looking at model scores.

## Limitations

- 25 cases is a pilot. Small gaps between setups are noise, so read the intervals.
- Cases are half fraud. Real traffic is about 3.5% fraud here, and precision would be much lower.
- Accounts are inferred from card details. Some are wrong.
- There are no merchant or user IDs, so nothing here measures seller risk.
- Only about a quarter of payments have device data.
- The model trained on labels right up to the validation period, without the reporting delay.
- The Reviewer's LLM is the same model as the Analyst, so they may share blind spots.
- LLM answers can change between runs, and each case is run once.
- The code check confirms that numbers match. It cannot confirm that a claim matters.

## Responsible AI

- **Human decision.** The tool suggests and never blocks an account. A human should read the evidence.
- **False alarms hurt real people.** A wrong flag can freeze someone's money, so the table
  counts false alarms separately from missed frauds.
- **Privacy.** The data is anonymised, but the free Gemini tier may use inputs to improve
  Google's products. Real customer data would need a paid or private deployment.
- **Guilt by association.** Sharing a device with a fraudster is a lead, not proof. Families
  and shared computers look the same.
- **Fairness.** Region and email provider can stand in for protected traits. This project has
  not tested for that, and a real system must.
- **Prompt injection.** Fields such as device name are controlled by the payer. Prompts treat
  tool output as data, SQL is read-only, and the sandbox has no file or network access.
