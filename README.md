# HDRL Executioner (Institutional V3)

A high-performance, local simulation and reinforcement learning engine designed for testing semantic and text-driven trading strategies.

This repository provides an institutional-grade pipeline that decouples Large Language Model (LLM) inference from Reinforcement Learning (RL) execution, enabling deep learning models to process microsecond-accurate Limit Order Book (LOB) data without hardware bottlenecks.

## Architecture Overview

The system is divided into four distinct operational phases to ensure memory safety and massive parallelism on constrained hardware:

1. **Data Engineering (`build_sync_dataset_v2.py`)**
   * **Framework:** Polars
   * **Function:** Ingests raw L2 snapshot CSVs and historical news feeds. Performs an exact microsecond `as-of` temporal join to align news events with the exact state of the order book without look-ahead bias. Outputs highly compressed Parquet files.

2. **Semantic Decoupling (`compute_offline_embeddings.py`)**
   * **Framework:** Ollama (Qwen 2.5 3B) / HuggingFace
   * **Function:** Runs offline batch generation. Processes historical news events into 2048-dimensional semantic embedding vectors and native sentiment scores. Injects these vectors back into the Parquet dataset and forward-fills them, eliminating the need for synchronous LLM inference during RL training.

3. **RL Environment & Cython Simulator (`sync_replay_env_v3.py` & `c_matching_engine.pyx`)**
   * **Framework:** Gymnasium, Cython, NumPy
   * **Function:** Provides a microsecond-fast OpenAI Gym environment. The core matching engine is compiled in C++ (Cython) and features a stochastic `LatencyQueue` that natively simulates network delay and adverse selection.

4. **Deep Reinforcement Learning (`train_hdrl_v3.py`)**
   * **Framework:** Stable-Baselines3 (PPO), PyTorch
   * **Function:** Executes Proximal Policy Optimization (PPO) over the pre-computed embedding vectors. Supports multi-core parallelism (`SubprocVecEnv`), continuous TensorBoard logging, and automated checkpointing.

5. **Production Deployment (`ipc/` & `risk_engine/`)**
   * **Function:** Provides the blueprint for live trading. Includes a deterministic C++ Risk Gate for nanosecond fat-finger prevention and a Shared Memory Matrix (`multiprocessing.shared_memory`) for zero-copy Inter-Process Communication (IPC) across a multi-ticker universe.

## Prerequisites

* Python 3.12+
* C++ Compiler (`gcc` or `clang` for Cython extensions)
* NVIDIA GPU (Optional but recommended for LLM embedding generation and PyTorch training)

```bash
pip install -r requirements.txt
```

## Quick Start Pipeline

### 1. Compile the C-Matching Engine
```bash
python setup_cython.py build_ext --inplace
mv c_matching_engine.*.so hdrl-executioner/
```

### 2. Build the Synchronous Dataset
```bash
python build_sync_dataset_v2.py \
    --l2 test_l2.csv \
    --news test_news.csv \
    --out test_output_v2.parquet
```

### 3. Generate Offline Semantic Embeddings
```bash
python compute_offline_embeddings.py \
    --input test_output_v2.parquet \
    --output test_embeddings.parquet \
    --ticker XYZ
```

### 4. Train the RL Agent
```bash
python hdrl-executioner/train_hdrl_v3.py
```
*Monitor training via TensorBoard: `tensorboard --logdir hdrl-executioner/tensorboard_logs/`*

---

*Note: Legacy V1 and V2 prototype scripts, including REST API execution wrappers for Alpaca, have been moved to `archive_v1/` for reference.*

*For the definitive guide on transitioning this architecture from a research laboratory to a live, institutional-grade execution system (including data procurement, co-location, and synthetic generation techniques), see [PRODUCTION_UPGRADE_PATH.md](PRODUCTION_UPGRADE_PATH.md).*
