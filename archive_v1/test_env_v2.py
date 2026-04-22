import warnings
import sys
import os
import time
warnings.filterwarnings("ignore")

# Add the hyphenated directory to the path so we can import from it
sys.path.append(os.path.join(os.path.dirname(__file__), "hdrl-executioner"))
from sync_replay_env_v2 import SyncReplayEnvV2

def test_sync_env_v2():
    print("Initializing SyncReplayEnvV2...")
    
    start_time = time.time()
    # Use the test embeddings generated from Phase 2
    env = SyncReplayEnvV2(data_path="test_embeddings.parquet", ticker="XYZ")
    
    state, _ = env.reset()
    print(f"Initial State (Step 0) vector size: {len(state)}")
    print(f"Initial Sentiment: {state[5]}")
    
    done = False
    step = 0
    
    run_start = time.time()
    while not done:
        action = 0 # Hold
        state, reward, terminated, truncated, info = env.step(action)
        step += 1
        print(f"Step {step} | Event Type: {env.df['Event_Type'][step]} | Sentiment: {info['sentiment']:.2f}")
        done = terminated or truncated
        
    run_end = time.time()
    
    print(f"\n--- Environment Performance Benchmark ---")
    print(f"Total Steps: {step}")
    print(f"Execution Time (Excl. Init): {(run_end - run_start)*1000:.2f} ms")
    print(f"Average Step Time: {((run_end - run_start)*1000)/step:.3f} ms")

if __name__ == "__main__":
    test_sync_env_v2()