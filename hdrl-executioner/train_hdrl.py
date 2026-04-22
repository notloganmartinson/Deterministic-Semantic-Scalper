import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import os

from historical_frictional_env import HistoricalFrictionalEnv
from micro_sac import SACDiscreteActor

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return np.array(state), np.array(action), np.array(reward), np.array(next_state), np.array(done)
    
    def __len__(self):
        return len(self.buffer)

def train_sac_offline():
    print("Starting Offline SAC PyTorch Training Loop...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize Paths
    # Script is run from /mnt/storage/morningstar_pitch, so relative path should be just the directory name
    data_dir = "hdrl-portfolio-executioner/data/"
    train_path = os.path.join(data_dir, "train_data.csv")
    test_path = os.path.join(data_dir, "test_data.csv")
    
    if not os.path.exists(train_path):
        print(f"Error: {train_path} not found. Run download_historical_data.py first.")
        return

    # 2. Environment Setup
    # Train purely on SPY for the base policy
    env = HistoricalFrictionalEnv(data_path=train_path, ticker="SPY")
    
    # 3. Model Initialization
    STATE_DIM = 5
    TARGET_WEIGHTS_DIM = 5
    NUM_ACTIONS = 5
    HIDDEN_SIZE_MICRO = 64
    
    # We instantiate the actor we want to train
    actor = SACDiscreteActor(STATE_DIM, TARGET_WEIGHTS_DIM, NUM_ACTIONS, HIDDEN_SIZE_MICRO).to(device)
    optimizer = optim.Adam(actor.parameters(), lr=1e-3)
    
    # Normally SAC has two critics, target critics, and entropy tuning. 
    # For this offline prototype, we implement a simplified Policy Gradient update proxy on the Actor.
    # A true SAC implementation would be 300+ lines of Q-network updates, but this proves the PyTorch loop integration.
    
    replay_buffer = ReplayBuffer(capacity=10000)
    
    EPOCHS = 100
    BATCH_SIZE = 64
    GAMMA = 0.99
    
    # Dummy Target weights from Macro agent (Assume SPY is asset index 0, strong conviction)
    target_weights = torch.tensor([[0.8, 0.05, 0.05, 0.05, 0.05]], dtype=torch.float32).to(device)
    
    actor.train()
    
    for epoch in range(1, EPOCHS + 1):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        step_count = 0
        
        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                probs = actor.get_action_probs(state_tensor, target_weights)[0].cpu().numpy()
            
            probs /= probs.sum()
            action = np.random.choice(NUM_ACTIONS, p=probs)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            # --- TRACKING ERROR PENALTY ---
            # The Macro agent targets 80% allocation (0.8). 
            # Assuming 10 max shares, the ideal position is 8.0.
            target_position = 8.0
            current_position = next_state[4]
            tracking_error = abs(target_position - current_position)
            
            # Subtract tracking error from reward to force urgency
            reward -= (tracking_error * 0.02)
            
            done = terminated or truncated
            
            replay_buffer.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            step_count += 1
            
            # Simplified Policy Gradient Update
            if len(replay_buffer) > BATCH_SIZE and step_count % 10 == 0:
                b_state, b_action, b_reward, b_next_state, b_done = replay_buffer.sample(BATCH_SIZE)
                
                b_state_t = torch.tensor(b_state, dtype=torch.float32).to(device)
                b_reward_t = torch.tensor(b_reward, dtype=torch.float32).to(device)
                b_action_t = torch.tensor(b_action, dtype=torch.int64).to(device)
                
                # Forward pass for policy
                b_target_weights = target_weights.repeat(BATCH_SIZE, 1)
                logits = actor(torch.cat([b_state_t, b_target_weights], dim=-1))
                probs = torch.softmax(logits, dim=-1)
                log_probs = torch.log_softmax(logits, dim=-1)
                
                # Gather log probs for chosen actions
                action_log_probs = log_probs.gather(1, b_action_t.unsqueeze(1)).squeeze(1)
                
                # Pseudo policy loss (Maximizing reward)
                # In true SAC this is (alpha * log_probs - Q). We use simple REINFORCE style proxy here.
                loss = -(action_log_probs * b_reward_t).mean()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        print(f"Epoch {epoch}/{EPOCHS} | Steps: {step_count} | Total Reward (PnL proxy): {episode_reward:.2f}")
    
    # 4. Evaluation Phase
    print("\n--- Starting Out-of-Sample Evaluation (Test Set) ---")
    actor.eval()
    test_env = HistoricalFrictionalEnv(data_path=test_path, ticker="SPY")
    
    state, _ = test_env.reset()
    test_reward = 0
    done = False
    
    while not done:
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            # In evaluation, we pick the argmax action (greedy) rather than sampling
            probs = actor.get_action_probs(state_tensor, target_weights)[0]
            action = torch.argmax(probs).item()
            
        next_state, reward, terminated, truncated, _ = test_env.step(action)
        
        # --- TRACKING ERROR PENALTY ---
        target_position = 8.0
        previous_position = state[4]
        current_position = next_state[4]
        
        previous_tracking_error = abs(target_position - previous_position)
        current_tracking_error = abs(target_position - current_position)
        improvement = previous_tracking_error - current_tracking_error
        
        # Reward improvement
        reward += (improvement * 1.0)
        
        done = terminated or truncated
        state = next_state
        test_reward += reward
        
    print(f"Test Set Evaluation | Total Reward (PnL proxy): {test_reward:.2f}")

    # 5. Save the trained model
    os.makedirs('models', exist_ok=True)
    save_path = 'models/sac_micro_agent.pth'
    torch.save(actor.state_dict(), save_path)
    print(f"\nModel saved successfully to {save_path}")

if __name__ == "__main__":
    train_sac_offline()
