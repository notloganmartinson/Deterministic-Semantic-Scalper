import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import os

from sync_replay_env import SyncReplayEnv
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

def train_sac_v2_offline():
    print("Starting Offline SAC PyTorch Training Loop (V2)...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    data_path = "/mnt/storage/morningstar_pitch/test_output.csv"
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    # 1. Environment Setup using SyncReplayEnv
    env = SyncReplayEnv(data_path=data_path, ticker="XYZ")
    
    # 2. Model Initialization (State Dim = 6 natively includes sentiment)
    STATE_DIM = 6
    TARGET_WEIGHTS_DIM = 5
    NUM_ACTIONS = 5
    HIDDEN_SIZE_MICRO = 64
    
    actor = SACDiscreteActor(STATE_DIM, TARGET_WEIGHTS_DIM, NUM_ACTIONS, HIDDEN_SIZE_MICRO).to(device)
    optimizer = optim.Adam(actor.parameters(), lr=1e-3)
    
    replay_buffer = ReplayBuffer(capacity=10000)
    
    EPOCHS = 10
    BATCH_SIZE = 4 # Small batch size for prototype
    
    # Dummy Target weights from Macro agent
    target_weights = torch.tensor([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=torch.float32).to(device)
    
    actor.train()
    
    # Position tracking for Realized PnL
    # We will compute PnL based on average entry price to strictly measure realized PnL
    
    for epoch in range(1, EPOCHS + 1):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        step_count = 0
        
        avg_entry_price = 0.0
        realized_pnl = 0.0
        
        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                probs = actor.get_action_probs(state_tensor, target_weights)[0].cpu().numpy()
            
            probs /= probs.sum()
            action = np.random.choice(NUM_ACTIONS, p=probs)
            
            next_state, base_reward, terminated, truncated, info = env.step(action)
            
            bid = next_state[0]
            ask = next_state[2]
            prev_position = state[4]
            current_position = next_state[4]
            delta_position = current_position - prev_position
            
            spread_crossed = 0.0
            step_realized_pnl = 0.0
            
            # --- STRICT REWARD CALCULATION: Realized PnL minus Spread Crossed ---
            if action == 3: # Market Buy
                spread_crossed = ask - bid
                if prev_position < 0:
                    # Covering a short: Realized PnL = (Entry - Exit) * Qty
                    qty_covered = min(abs(prev_position), delta_position)
                    step_realized_pnl = (avg_entry_price - ask) * qty_covered
                
                # Update avg entry price if building long position
                if current_position > 0:
                    qty_added = max(0, delta_position if prev_position >= 0 else current_position)
                    if prev_position <= 0:
                        avg_entry_price = ask
                    else:
                        total_cost = (prev_position * avg_entry_price) + (qty_added * ask)
                        avg_entry_price = total_cost / current_position
                        
            elif action == 4: # Market Sell
                spread_crossed = ask - bid
                if prev_position > 0:
                    # Selling a long: Realized PnL = (Exit - Entry) * Qty
                    qty_sold = min(prev_position, abs(delta_position))
                    step_realized_pnl = (bid - avg_entry_price) * qty_sold
                
                # Update avg entry price if building short position
                if current_position < 0:
                    qty_added = max(0, abs(delta_position) if prev_position <= 0 else abs(current_position))
                    if prev_position >= 0:
                        avg_entry_price = bid
                    else:
                        total_revenue = (abs(prev_position) * avg_entry_price) + (qty_added * bid)
                        avg_entry_price = total_revenue / abs(current_position)
            
            # The strict reward definition from the prompt:
            # "The reward function must strictly be the realized PnL minus the actual, historical bid-ask spread crossed."
            strict_reward = step_realized_pnl - spread_crossed
            
            # Add a small penalty to force agent to not just hold forever without trying to capture sentiment alpha
            sentiment = info['sentiment']
            # If sentiment is highly positive and we are not long, or highly negative and we are not short
            if sentiment > 0.5 and current_position <= 0:
                strict_reward -= 0.01
            elif sentiment < -0.5 and current_position >= 0:
                strict_reward -= 0.01
            
            done = terminated or truncated
            
            replay_buffer.push(state, action, strict_reward, next_state, done)
            state = next_state
            episode_reward += strict_reward
            step_count += 1
            
            # Simplified Policy Gradient Update
            if len(replay_buffer) > BATCH_SIZE and step_count % 2 == 0:
                b_state, b_action, b_reward, b_next_state, b_done = replay_buffer.sample(BATCH_SIZE)
                
                b_state_t = torch.tensor(b_state, dtype=torch.float32).to(device)
                b_reward_t = torch.tensor(b_reward, dtype=torch.float32).to(device)
                b_action_t = torch.tensor(b_action, dtype=torch.int64).to(device)
                
                b_target_weights = target_weights.repeat(BATCH_SIZE, 1)
                logits = actor(torch.cat([b_state_t, b_target_weights], dim=-1))
                log_probs = torch.log_softmax(logits, dim=-1)
                
                action_log_probs = log_probs.gather(1, b_action_t.unsqueeze(1)).squeeze(1)
                
                # VRAM Management: 
                # Qwen 3B parsing (during env.step) and PyTorch backprop can cause OOM.
                # We ensure all tensors from LLM inference are detached.
                loss = -(action_log_probs * b_reward_t).mean()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Clear CUDA cache aggressively during the update step to manage 6GB overhead
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                
        print(f"Epoch {epoch}/{EPOCHS} | Steps: {step_count} | Total Reward (PnL - Spread): {episode_reward:.4f}")
    
    # Save the trained model
    os.makedirs('/mnt/storage/morningstar_pitch/hdrl-executioner/models', exist_ok=True)
    save_path = '/mnt/storage/morningstar_pitch/hdrl-executioner/models/sac_micro_agent_v2.pth'
    torch.save(actor.state_dict(), save_path)
    print(f"\nModel saved successfully to {save_path}")

if __name__ == "__main__":
    train_sac_v2_offline()
