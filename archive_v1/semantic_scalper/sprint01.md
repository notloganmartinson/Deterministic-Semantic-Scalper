SYSTEM INSTRUCTION: You are an expert AI/ML Quantitative Engineer building System 1 as defined in CONTEXT.md. 

TASK: Execute Sprint 1. 
Write a complete, executable Python script named `core_bus.py`. 
Use `asyncio` and `pyzmq` to create a local in-memory data pipeline. 
1. Create an async function `mock_exchange(port)` (the publisher) that broadcasts random financial headlines with timestamps and tickers every 0.5 to 2.5 seconds.
2. Create an async function `ingestion_engine(port)` (the subscriber) that listens to the bus and prints the received headline and sub-millisecond network latency to the console.
3. Run both concurrently. Ensure logging is clean and timestamped. Do NOT implement any LLM logic yet.
