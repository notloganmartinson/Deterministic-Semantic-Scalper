SYSTEM INSTRUCTION: Continue building the V2 Integration.

TASK: Execute Sprint 3 - Agent State Overhaul.
1. Modify `micro_sac.py` and `macro_xlstm.py`.
2. Expand the `input_dim` of both networks to accept the continuous `sentiment_score` feature natively.
3. Remove all deterministic "override" logic from the previous architecture. The agent must rely strictly on the neural network weights to map the sentiment score to an execution action.
