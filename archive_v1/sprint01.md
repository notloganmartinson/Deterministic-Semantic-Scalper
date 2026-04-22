SYSTEM INSTRUCTION: You are an expert AI/ML Quantitative Engineer overhauling the integration architecture as defined in CONTEXT.md.

TASK: Execute Sprint 1 - Unified Data Engine.
1. Write a script `build_sync_dataset.py`.
2. It must load a high-fidelity Level 2 tick dataset (Bid, Bid_Size, Ask, Ask_Size, Timestamp) and a Historical News dataset (Headline, Timestamp).
3. Merge them into a single, chronologically sorted DataFrame or HDF5 store. 
4. Forward-fill the L2 state so that at any given millisecond, the exact state of the order book is known when a news event fires. No 5-minute OHLC candles.
