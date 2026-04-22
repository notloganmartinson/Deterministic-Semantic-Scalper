# PROJECT OVERVIEW: System 1 - Deterministic Semantic Scalper

## 1. Objective
Build an ultra-low-latency, agentic news arbitrage system designed to execute short-duration momentum scalps based on real-time financial news sentiment. The architecture enforces a "Tools First, LLM Explains" paradigm: the LLM is restricted exclusively to translating unstructured text into structured JSON. All execution, parsing, and risk calculations are handled by deterministic Python.

## 2. Hardware Constraints & Deployment Reality
* **Compute:** Local execution on an NVIDIA RTX 2060 (Turing architecture) with 6GB of VRAM, paired with 16GB of System RAM.
* **Model:** Qwen 2.5 3B quantized to GGUF INT4 format, served locally via Ollama to completely bypass cloud REST API network latency.
* **Memory Management:** Because the Turing architecture lacks native FP4 support (found in newer Blackwell cards), the system incurs dequantization overhead in VRAM (converting INT4 back to FP16 for activation). The Python architecture must strictly optimize prompt length to keep the KV cache empty and prevent memory overflow/CPU spilling.

## 3. The IML Regulatory Framework (Post-PDT)
The system operates under the SR-FINRA-2025-017 Intraday Margin Level (IML) framework, which abolished the $25,000 Pattern Day Trader (PDT) requirement on April 14, 2026. 
* **The Rule:** The system must not execute an IML-reducing transaction that creates an intraday margin deficit exceeding the lesser of 5% of the account equity or $1,000. 
* **Enforcement:** A deterministic Risk Gate must simulate this margin check programmatically before any order routing occurs.

## 4. Architectural Pipeline (Sprint by Sprint)
* **Sprint 1 (Data Ingestion):** Ultra-low-latency in-memory messaging bus built with `pyzmq` and `asyncio`, utilizing System RAM to decouple ingestion from the processing layer without I/O bottlenecks.
* **Sprint 2 (Agentic Extraction):** Asynchronous Python script routing data to the local Ollama instance without blocking the event loop. The LLM must output strict JSON: `{"ticker": "str", "sentiment_score": float, "confidence": float, "catalyst_type": "str"}`.
* **Sprint 3 (Deterministic Risk Gate):** Python script parses the JSON. If `sentiment_score` > 0.80, it simulates the IML check against a mock account equity. 
* **Sprint 4 (Execution Routing):** If cleared by the Risk Gate, the system routes the trade via a simulated high-performance TCP connection, logging total pipeline latency.

## 5. Engineering Standards
* The pipeline must be fully asynchronous.
* No LLM-driven execution logic or math.
* All JSON outputs must be sanitized programmatically (stripping markdown) to prevent fatal decode errors.
