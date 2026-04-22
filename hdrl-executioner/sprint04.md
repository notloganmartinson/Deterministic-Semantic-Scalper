SYSTEM INSTRUCTION: Continue building System 3.

TASK: Execute Sprint 4.
Write the final orchestration script named `hdrl_orchestrator.py` utilizing `asyncio`.
1. Import the components from Sprints 1, 2, and 3.
2. Create an async loop that simulates the passage of time.
3. Every 50 iterations (simulating 5-minute intervals), invoke the `macro_xlstm` model to generate new target portfolio weights.
4. Every 1 iteration (simulating 1-second intervals), invoke the `micro_sac` model to take an action based on the target weights and the `L2FrictionalEnv` state.
5. IMPLEMENT THE IML RISK GATE: Before passing a "Market Buy" or "Market Sell" action to the environment, check it against a simulated account equity of $30,000. If the action would create an intraday margin deficit > $1,000, intercept the action and force it to "Hold" (0). 
6. Log the interactions cleanly to the terminal (e.g., "[MACRO] New Allocation: X", "[MICRO] Action: Market Buy | Slippage: $Y | IML Gate: Cleared").
