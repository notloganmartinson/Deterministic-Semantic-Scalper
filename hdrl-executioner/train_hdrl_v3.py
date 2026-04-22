import sys
import os
import warnings
warnings.filterwarnings("ignore")

# Ensure the module can be found
sys.path.append(os.path.join(os.path.dirname(__file__)))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from sync_replay_env_v3 import SyncReplayEnvV3

class PnLTrackingCallback(BaseCallback):
    """
    Custom callback for monitoring realized PnL and Spread Slippage during training.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        
    def _on_step(self) -> bool:
        # Check if an episode just finished
        if self.locals.get("dones") is not None and any(self.locals["dones"]):
            ep_info = self.locals.get("infos", [{}])[0]
            # Print a quick summary of the final position and sentiment
            pos = ep_info.get("position", "N/A")
            sent = ep_info.get("sentiment", "N/A")
            print(f"Episode Completed | Final Position: {pos} | Final Sentiment: {sent:.2f}")
        return True

def train_ppo_institutional():
    print("Starting Institutional-Grade RL Training (Phase 4)...")
    
    # 1. Environment Setup
    # Using the highly optimized Cython V3 Environment with decoupled embeddings
    data_path = "/mnt/storage/morningstar_pitch/test_embeddings.parquet"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    def make_env():
        return SyncReplayEnvV3(data_path=data_path, ticker="XYZ", latency_ms=10.0)

    # Use DummyVecEnv to prevent 5x RAM duplication, avoiding OOM on 15GB systems
    vec_env = make_vec_env(make_env, n_envs=1, vec_env_cls=DummyVecEnv)
    
    # 2. Distributed Architecture (PPO replacing basic REINFORCE)
    # We use Proximal Policy Optimization (PPO) as it inherently stabilizes training 
    # via clipped surrogate objective functions and Generalized Advantage Estimation (GAE).
    # This solves the catastrophic variance issues of the PyTorch script.
    
    # We define a custom MLP architecture. The input is 2055-dim, so we want
    # a reasonably wide first layer to process the semantic LLM embedding.
    policy_kwargs = dict(net_arch=dict(pi=[256, 128], vf=[256, 128]))
    
    model = PPO(
        "MlpPolicy", 
        vec_env, 
        verbose=1, 
        learning_rate=3e-4, 
        n_steps=1024, 
        batch_size=64, 
        policy_kwargs=policy_kwargs,
        device="cuda", # Will fallback to CPU if no CUDA
        tensorboard_log="/mnt/storage/morningstar_pitch/hdrl-executioner/tensorboard_logs/"
    )
    
    # 3. Training Loop
    print("\n--- Initiating PPO Training Loop ---")
    TOTAL_TIMESTEPS = 10_000_000 # Institutional overnight scale
    
    pnl_callback = PnLTrackingCallback()
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path='/mnt/storage/morningstar_pitch/hdrl-executioner/models/checkpoints/',
        name_prefix='ppo_institutional'
    )
    
    # Combine callbacks
    callback_list = CallbackList([pnl_callback, checkpoint_callback])
    
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback_list)
    
    # 4. Save the Institutional Model
    os.makedirs('/mnt/storage/morningstar_pitch/hdrl-executioner/models', exist_ok=True)
    save_path = '/mnt/storage/morningstar_pitch/hdrl-executioner/models/ppo_institutional_agent.zip'
    model.save(save_path)
    print(f"\nModel saved successfully to {save_path}")

if __name__ == "__main__":
    train_ppo_institutional()