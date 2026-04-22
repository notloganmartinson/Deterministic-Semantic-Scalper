# PROJECT OVERVIEW: Morningstar AI Prototype - Agentic Orchestration

## 1. Objective
Build an end-to-end, multi-agent trading architecture that merges Natural Language Processing (System 1) with Hierarchical Deep Reinforcement Learning (System 3). This orchestration demonstrates the ability to ingest live market data, perform localized semantic parsing, trigger inter-process communication, and execute live paper trades.

## 2. System Architecture & The ZeroMQ Bridge
The pipeline consists of four distributed microservices operating within consumer hardware constraints:
* **The Ingestion Layer:** Ingests live WebSocket streams from Alpaca (News and L1 Quotes), pumping them directly into RAM buffers to bypass SSD I/O bottlenecks and prevent data congestion.
* **System 1 (Semantic Scalper):** Subscribes to the live news stream. A local Qwen 2.5 3B model parses the text into JSON. If sentiment is exceptionally high, it publishes an `ALPHA_SIGNAL` to the ZeroMQ bridge.
* **System 3 (HDRL Executioner):** Maintains a live state space of the L1 order book. It subscribes to the `ALPHA_SIGNAL`. When a signal is received, it overrides the xLSTM Macro-Agent's input, forcing the SAC Micro-Agent to aggressively execute a position.
* **The Execution Layer:** Replaces simulated terminal logging with asynchronous REST API calls to the Alpaca Paper Trading endpoint, simulating real-world execution and slippage tracking.

## 3. The IML Regulatory Framework
All executions strictly pass through a deterministic "Risk Gate" that mathematically verifies the Intraday Margin Level (IML) prior to routing. If an incoming `ALPHA_SIGNAL` instructs a trade that would breach the $1,000 / 5% margin deficit limit, the execution must be programmatically rejected or downgraded.

## 4. Engineering Standards
* Use `alpaca-py` for all live WebSocket connections and REST API order routing.
* Use `pyzmq` for all inter-process communication (IPC) between System 1 and System 3.
* Maintain strict asynchronous operations (`asyncio`) to ensure the event loop is never blocked by network I/O or GPU inference.
