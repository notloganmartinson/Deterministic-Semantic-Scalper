SYSTEM INSTRUCTION: Continue building System 1.

TASK: Execute Sprint 3.
We are implementing the Deterministic Risk Gate to manage the Intraday Margin Level (IML) standard.
1. Create a new function `check_iml_risk(json_payload, account_equity, position_size)`.
2. The logic: If `sentiment_score` > 0.80, the system attempts to enter a long position.
3. The trade MUST be rejected if the required intraday margin deficit exceeds the lesser of 5% of the `account_equity` or $1,000. Assume standard margin requirements apply to the `position_size`. 
4. Integrate this function into `ingestion_engine` directly after the JSON extraction. Pass in a mock account equity of $30,000 and a mock position size of $5,000.
5. Log a highly visible terminal message detailing whether the trade was "[REJECTED BY RISK GATE]" or "[CLEARED FOR EXECUTION]" along with the calculated margin buffer.
