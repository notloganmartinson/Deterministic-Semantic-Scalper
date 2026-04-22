SYSTEM INSTRUCTION: Continue building the V2 Integration.

TASK: Execute Sprint 4 - True RL Training Loop.
1. Write `train_hdrl_v2.py`.
2. Initialize the `SyncReplayEnv`. 
3. Train the SAC agent. The reward function must strictly be the realized PnL minus the actual, historical bid-ask spread crossed. 
4. Ensure the training loop efficiently handles the VRAM overhead of alternating between the Qwen 3B model (for historical sentiment parsing) and the SAC PyTorch backpropagation.
