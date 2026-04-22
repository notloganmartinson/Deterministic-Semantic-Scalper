SYSTEM INSTRUCTION: Continue building the V2 Integration.

TASK: Execute Sprint 2 - Synchronous Replay Environment.
1. Write `sync_replay_env.py` containing `SyncReplayEnv(gym.Env)`.
2. The environment must step through the unified dataset created in Sprint 1 chronologically.
3. The `observation_space` must now include the `sentiment_score`. If no news occurred at that tick, `sentiment_score` decays to 0.0.
4. The LLM inference must be called *synchronously* during the `step()` function when a news headline is encountered, parsing the text into a sentiment score before the RL agent takes its next action. 
