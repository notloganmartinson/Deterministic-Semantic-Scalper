SYSTEM INSTRUCTION: Continue building System 1.

TASK: Execute Sprint 2.
Refactor `core_bus.py` to include the Semantic Router and Agentic Extraction without blocking the async event loop.
1. Import `AsyncClient` from the `ollama` library and `re` for regex string manipulation.
2. Inside `ingestion_engine`, when a message is received, immediately log: `[OLLAMA] Routing headline to Qwen 3B for semantic parsing...`
3. Route the headline to a local Ollama model (model="qwen2.5:3b") using `await AsyncClient().chat(...)`. You MUST use the async client so the ZeroMQ subscriber is not blocked while the GPU computes.
4. Prompt the model to output ONLY a raw JSON payload. Required schema: {"ticker": "str", "sentiment_score": "float between -1.0 and 1.0", "confidence": "float", "catalyst_type": "str"}.
5. Clean the LLM response programmatically: use regex or string replacement to strip any markdown formatting (like ```json and ```) before passing it to `json.loads()`.
6. Print the parsed JSON to the console. Handle `json.JSONDecodeError` cleanly with a try/except block so the bus never crashes.
