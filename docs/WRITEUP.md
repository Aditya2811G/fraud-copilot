# Agentic Fraud Investigation Copilot: one-page write-up

**Problem.** Fraud models give a score. An investigator still has to look up the account's
history, find linked accounts and write a justification. LLMs can do that work, but they can
also invent facts, which is unacceptable when someone's money may be frozen.

**Approach.** Three agents in LangGraph work on one payment. The Investigator calls three tools:
SQL over past payments, a knowledge graph of accounts and devices, and an XGBoost score. The
Analyst gives a verdict with claims, each citing a tool result. The Reviewer checks every cited
value in code, then checks the wording with an LLM. Unsupported claims are removed.

**Data.** IEEE-CIS: 590,540 real, anonymised card payments, 3.5% fraud. It is split by time. Each
case sees only earlier payments, and fraud reports appear after a 30-day delay.

**Evaluation.** Cases are randomly chosen from the newest 20% of payments, half of them fraud.
I compared two LLMs, removed the graph to measure its value, and included XGBoost alone as the
baseline to beat.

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

## What I learned

_Write three sentences here after reading your results: what worked, what did not, and one
thing that surprised you. Use only numbers from the table._

**Limits.** The sample is small, accounts are inferred, and there is no merchant data. The tool
advises and a human decides.
