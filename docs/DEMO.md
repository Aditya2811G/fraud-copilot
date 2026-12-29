# Two-minute demo script

Run one case before recording, so that you know what appears. Demo cases are tuning cases,
never test cases.

**0:00 Problem.** "A fraud model says this payment is risky. It doesn't say why, and someone
has to investigate. This copilot does the legwork and shows its evidence."

**0:15 Start.** Choose a payment, leave the graph on, and press Investigate. "The Investigator
picks its own tools: SQL for history, the graph for linked accounts, XGBoost for the score."

**0:40 Graph.** Point at the thick-bordered payment, then its account and device. "Red means
linked to a confirmed fraud. Devices shared by too many people are ignored."

**1:00 Claims.** Open one claim and find its value under All evidence. "Every claim cites a
field, and code checks that the value is really there."

**1:20 Rejection.** Show a rejected claim if there is one. If not, say: "Unsupported claims are
removed before a human sees the summary."

**1:35 Results.** Show the README table. Say how the agents compare with XGBoost alone, and
whether the graph helped, including if it did not.

**1:50 Close.** "It advises and a human decides. Next I would test more cases and check for bias."
