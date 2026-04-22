SYSTEM INSTRUCTION: Continue building System 3.

TASK: Execute Sprint 2.
Write a complete script named `macro_xlstm.py` that contains the PyTorch architecture for the High-Level Strategist.
1. Implement a streamlined version of the xLSTM-TS architecture (Extended LSTM for Time Series) in PyTorch. 
2. The network should take a sequence of shape `(batch_size, seq_len, features)`. Use exponential gating (represented simply by standard LSTM layers modified with an exponential activation on the cell state updates, if native xLSTM kernels are unavailable).
3. The output layer must produce a tensor of shape `(batch_size, num_assets)` passed through a Softmax activation. This represents the target portfolio weights (ensuring they sum to 1.0).
4. Include a dummy `forward()` pass in the `if __name__ == "__main__":` block with random data to prove the tensor dimensions align perfectly and VRAM consumption is low.
