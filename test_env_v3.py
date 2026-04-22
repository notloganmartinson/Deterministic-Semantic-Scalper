import warnings
import sys
import os
import time
warnings.filterwarnings("ignore")

# Add the hyphenated directory to the path so we can import from it
sys.path.append(os.path.join(os.path.dirname(__file__), "hdrl-executioner"))
from sync_replay_env_v3 import SyncReplayEnvV3

def test_sync_env_v3():
    print("Initializing SyncReplayEnvV3...")
    
    start_time = time.time()
    # Use the test embeddings generated from Phase 2
    # Latency set to 150ms for the test dataset because the dataset has massive 100-200ms gaps
    env = SyncReplayEnvV3(data_path="test_embeddings.parquet", ticker="XYZ", latency_ms=10.0)
    
    state, _ = env.reset()
    print(f"Initial State (Step 0) vector size: {len(state)}")
    print(f"Initial Sentiment: {state[5]}")
    print(f"Initial Time Since News (ms): {state[6]}")
    
    done = False
    step = 0
    
    run_start = time.time()
    while not done:
        # Issue a Market Buy order at step 0
        action = 3 if step == 0 else 0 
        state, reward, terminated, truncated, info = env.step(action)
        step += 1
        
        print(f"Step {step} | Sentiment: {info['sentiment']:.2f} | Time Since News: {info['time_since_news_ms']} ms | Position: {info['position']} | Reward: {reward}")
        done = terminated or truncated
        
    run_end = time.time()
    
    print(f"\n--- Environment Performance Benchmark ---")
    print(f"Total Steps: {step}")
    print(f"Execution Time (Excl. Init): {(run_end - run_start)*1000:.2f} ms")
    print(f"Average Step Time: {((run_end - run_start)*1000)/step:.3f} ms")

if __name__ == "__main__":
    test_sync_env_v3()