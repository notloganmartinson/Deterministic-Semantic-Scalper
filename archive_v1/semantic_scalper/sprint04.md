SYSTEM INSTRUCTION: Continue building System 1.

TASK: Execute Sprint 4.
Finalize the execution routing and complete the pipeline.
1. Create an async function `route_execution(ticker, size)`.
2. This function should strictly only be invoked if `check_iml_risk` returns True.
3. Simulate a high-performance TCP connection to a broker by using `await asyncio.sleep(0.001)` (1 millisecond execution latency).
4. Log a definitive, colored (or highly visible) "TRADE EXECUTED" message to the console with the ticker, size, and the *total* pipeline latency (from the moment the initial message hit the ZeroMQ bus to this final execution). 
5. Ensure the entire script runs flawlessly as a cohesive, asynchronous pipeline. Do not leave any unused imports or unhandled exceptions.
