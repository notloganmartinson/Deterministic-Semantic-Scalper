SYSTEM INSTRUCTION: Continue building System 3.

TASK: Execute Sprint 3.
Write a complete script named `micro_sac.py` that contains the PyTorch inference architecture for the Low-Level Executioner.
1. Implement the Actor network for a Soft Actor-Critic (SAC) agent. 
2. The input to this Actor network must be a concatenated tensor of: The target portfolio weights (from Sprint 2) AND the current Level 2 order book state (from Sprint 1).
3. The output should be the probability distribution over the 5 discrete actions defined in the `L2FrictionalEnv`.
4. Wrap the inference method in `@torch.no_grad()` to explicitly guarantee that no gradients are stored, preserving our strict 6GB VRAM limit during live execution.
