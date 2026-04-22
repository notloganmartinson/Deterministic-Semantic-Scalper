import warnings
import sys
import os
warnings.filterwarnings("ignore")

# Add the hyphenated directory to the path so we can import from it
sys.path.append(os.path.join(os.path.dirname(__file__), "hdrl-executioner"))
from sync_replay_env import SyncReplayEnv

def test_sync_env():
    print("Initializing SyncReplayEnv...")
    # Use the test output generated from Sprint 1
    env = SyncReplayEnv(data_path="test_output.csv", ticker="XYZ")
    
    state, _ = env.reset()
    print(f"Initial State (Step 0): {state}")
    
    done = False
    step = 0
    while not done:
        # Take a dummy action (e.g., Hold)
        action = 0
        state, reward, terminated, truncated, info = env.step(action)
        step += 1
        print(f"Step {step} State: {state} | Info: {info}")
        done = terminated or truncated

if __name__ == "__main__":
    test_sync_env()
