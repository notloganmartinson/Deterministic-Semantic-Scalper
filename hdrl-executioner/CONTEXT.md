# PROJECT OVERVIEW: System 3 - Hierarchical Deep Reinforcement Learning (HDRL) Portfolio Executioner

## 1. Objective
Build an institutional-grade, two-tiered Hierarchical Deep Reinforcement Learning (HDRL) system designed to bridge the "sim-to-real" gap in algorithmic trading. The architecture separates strategic portfolio allocation from tactical microstructure execution.
* **The Macro-Agent (High-Level Strategist):** Uses an Extended Long Short-Term Memory for Time Series (xLSTM-TS) architecture to evaluate macro trends and output optimal target portfolio weights to maximize long-term risk-adjusted returns (Sharpe ratio).
* **The Micro-Agent (Low-Level Executioner):** Uses a Soft Actor-Critic (SAC) off-policy RL algorithm to transition the portfolio to the target weights while minimizing transaction costs, market impact, and bid-ask slippage.

## 2. Hardware Constraints & Deployment Reality
* **Compute:** Local execution on an NVIDIA RTX GPU with a strict 6GB VRAM limit, paired with 16GB of System RAM.
* **Memory Management:** * The 6GB VRAM is explicitly reserved for rapid forward-inference of the xLSTM-TS network and the SAC Multi-Layer Perceptrons (MLPs). xLSTM-TS's linear scaling $O(N)$ guarantees we avoid the $O(N^2)$ quadratic memory exhaustion of standard Transformers.
    * The 16GB System RAM is heavily leveraged to maintain the complex, memory-heavy state space representing the continuous Level 2 limit order book (LOB) depth.

## 3. The IML Regulatory Framework (Post-PDT)
The system operates under the SR-FINRA-2025-017 Intraday Margin Level (IML) framework. 
* **The Rule:** The system must not execute an IML-reducing transaction that creates an intraday margin deficit exceeding the lesser of 5% of the account equity or $1,000. 
* **Enforcement:** A deterministic Risk Gate must intercept the SAC agent's output. If the SAC agent chooses an aggressive "market order" that breaches the IML limit, the order must be rejected or downgraded to a passive limit order.

## 4. Architectural Pipeline (Sprint by Sprint)
* **Sprint 1 (Frictional Environment):** Build a custom Gymnasium (OpenAI Gym) environment running in System RAM that simulates Level 2 order book depth, liquidity replenishment, and explicit bid-ask spread penalties.
* **Sprint 2 (xLSTM-TS Macro Policy):** Implement the PyTorch architecture for the xLSTM-TS model. It will ingest simulated low-frequency data (5-minute intervals) and output a continuous vector representing target portfolio allocation.
* **Sprint 3 (SAC Micro Policy):** Implement the Soft Actor-Critic (SAC) agent. It operates at high frequency (1-second intervals), taking the xLSTM-TS target vector and L2 state as input, and outputs a discrete action space (Passive Bid, Passive Ask, Market Buy, Market Sell, Hold).
* **Sprint 4 (Orchestration & IML Risk):** Wire the Macro and Micro agents together asynchronously. Implement the deterministic IML Risk Gate right before simulated broker execution.

## 5. Engineering Standards
* Use `torch` for all neural network architectures.
* Use `gymnasium` for the RL environment.
* Use `numpy` and `asyncio` for high-performance state management.
* All code must be heavily optimized for VRAM efficiency (e.g., using `torch.no_grad()` during live inference loops).
