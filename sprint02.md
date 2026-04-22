SYSTEM INSTRUCTION: Continue integration based on CONTEXT.md.

TASK: Execute Phase B - The ZeroMQ Bridge.
1. Modify `core_bus.py` in the `deterministic-semantic-scalper` directory. Add a new ZeroMQ PUB socket bound to `tcp://*:5557`. In the `process_message` async function, if the parsed LLM `sentiment_score` is >= 0.90, publish the JSON payload to this new socket under the topic `ALPHA_SIGNAL`.
2. Modify `hdrl_orchestrator.py` in the `hdrl-portfolio-executioner` directory. Add a background async task that acts as a ZeroMQ SUB socket connected to `tcp://localhost:5557` listening for `ALPHA_SIGNAL`.
3. When `hdrl_orchestrator.py` receives the `ALPHA_SIGNAL`, it must intercept the standard loop and inject a high-confidence feature vector into the `macro_xlstm` model's input, forcing the agent to bias toward a long/aggressive position in the targeted ticker.
