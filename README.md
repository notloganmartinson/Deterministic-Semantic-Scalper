# System 1: Deterministic Semantic Scalper

This repository contains a prototype of an ultra-low-latency, agentic news arbitrage system designed to execute short-duration momentum scalps based on real-time financial news sentiment. The architecture enforces a "Tools First, LLM Explains" paradigm, ensuring deterministic execution and strict risk management alongside LLM-driven semantic parsing.

## Project Context

This prototype was developed as a technical demonstration and pitch for a role at Morningstar. It serves as a proof-of-concept for localized, low-latency financial natural language processing and deterministic risk gating.

The entire development process of this system was recorded and completed in **7 minutes and 30 seconds** using the **Gemini 3.1 CLI**. 

While the system presented here is a conceptual prototype operating under specific hardware constraints, the rapid development lifecycle illustrates the practical potential of AI-assisted engineering. It highlights how quickly complex, asynchronous architectures and experimental features can be scaffolded, iterated upon, and brought to a functional state.

## Architecture Overview

* **Data Ingestion:** An asynchronous, in-memory messaging bus built with `pyzmq` and `asyncio`.
* **Semantic Parsing:** Local inference using Qwen 2.5 3B (via Ollama) to asynchronously extract structured JSON sentiment data from unstructured financial headlines without blocking the event loop.
* **Deterministic Risk Gate:** Programmatic evaluation of Intraday Margin Level (IML) requirements before any execution routing is permitted.
* **Execution:** Simulated high-performance asynchronous TCP routing.

## Hardware & Deployment Constraints

This system was designed to operate entirely locally on consumer hardware (e.g., NVIDIA RTX 2060) to demonstrate cloud independence, avoiding network latency and rate limits associated with external REST APIs. The Python architecture rigorously optimizes the execution flow to manage VRAM overhead during local LLM inference.
