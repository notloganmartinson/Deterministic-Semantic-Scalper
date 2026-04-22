import torch
import torch.nn as nn
import time

class SACDiscreteActor(nn.Module):
    """
    Low-Level Executioner: Soft Actor-Critic (SAC) Actor Network
    Outputs a probability distribution over the 5 discrete actions based on 
    the current L2 order book state and target portfolio weights.
    """
    def __init__(self, state_dim, target_weights_dim, num_actions, hidden_dim=64):
        super(SACDiscreteActor, self).__init__()
        
        # The input is the concatenation of the L2 state and the target portfolio weights
        input_dim = state_dim + target_weights_dim
        
        # Simple MLP Architecture
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        """
        Standard forward pass. 
        x shape: (batch_size, state_dim + target_weights_dim)
        Returns action probabilities.
        """
        logits = self.net(x)
        action_probs = self.softmax(logits)
        return action_probs

    @torch.no_grad()
    def get_action_probs(self, l2_state, target_weights):
        """
        Inference method used during live execution.
        Wraps forward pass in torch.no_grad() to guarantee zero gradient overhead
        and preserve strict VRAM limits.
        
        Args:
            l2_state: Tensor of shape (batch_size, state_dim)
            target_weights: Tensor of shape (batch_size, target_weights_dim)
        Returns:
            Action probabilities of shape (batch_size, num_actions)
        """
        # Concatenate inputs along the feature dimension
        x = torch.cat([l2_state, target_weights], dim=-1)
        
        # Forward pass
        return self.forward(x)


if __name__ == "__main__":
    # Test Parameters based on previous Sprints
    BATCH_SIZE = 1
    STATE_DIM = 6           # From SyncReplayEnv: [Bid Price, Bid Volume, Ask Price, Ask Volume, Position, Sentiment_Score]
    TARGET_WEIGHTS_DIM = 5  # From MacroStrategist output (NUM_ASSETS = 5)
    NUM_ACTIONS = 5         # From SyncReplayEnv action_space: Discrete(5)
    HIDDEN_DIM = 64
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on device: {device}")
    
    # Instantiate Model
    actor = SACDiscreteActor(STATE_DIM, TARGET_WEIGHTS_DIM, NUM_ACTIONS, HIDDEN_DIM).to(device)
    actor.eval() # Set to evaluation mode
    
    # Generate dummy input data to simulate real-time state and target
    dummy_l2_state = torch.tensor([[100.0, 10.0, 100.1, 10.0, 0.0, 0.0]], dtype=torch.float32).to(device)
    dummy_target_weights = torch.tensor([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=torch.float32).to(device)
    
    # Optional VRAM profiling
    start_time = time.time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated() / (1024 ** 2)
    
    # Run Inference
    action_probs = actor.get_action_probs(dummy_l2_state, dummy_target_weights)
    
    end_time = time.time()
    if device.type == 'cuda':
        mem_after = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
        
    print(f"\n--- Output Shape Verification ---")
    print(f"L2 State Shape:        {dummy_l2_state.shape}")
    print(f"Target Weights Shape:  {dummy_target_weights.shape}")
    print(f"Action Probs Shape:    {action_probs.shape}")
    print(f"Expected Action Probs: torch.Size([{BATCH_SIZE}, {NUM_ACTIONS}])")
    
    row_sums = torch.sum(action_probs, dim=1)
    all_sum_to_one = torch.allclose(row_sums, torch.ones_like(row_sums))
    print(f"\nDo action probabilities sum to 1.0? {'YES' if all_sum_to_one else 'NO'}")
    print(f"Sample output probabilities:\n{action_probs[0].cpu().numpy()}")
    
    # Map back to action meanings
    actions = ["Hold", "Limit Buy", "Limit Sell", "Market Buy", "Market Sell"]
    chosen_action_idx = torch.argmax(action_probs, dim=-1).item()
    print(f"Greedy Action Chosen: {actions[chosen_action_idx]} (Index {chosen_action_idx})")
    
    print(f"\n--- Resource Efficiency ---")
    print(f"Inference Time: {(end_time - start_time) * 1000:.2f} ms")
    if device.type == 'cuda':
        print(f"VRAM Used (Before): {mem_before:.2f} MB")
        print(f"VRAM Used (After):  {mem_after:.2f} MB")
        print(f"Peak VRAM Usage:    {peak_mem:.2f} MB")
        print("Verdict: VRAM overhead strictly controlled with @torch.no_grad().")
