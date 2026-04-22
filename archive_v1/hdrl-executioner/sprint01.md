SYSTEM INSTRUCTION: You are an expert AI/ML Quantitative Engineer building System 3 as defined in CONTEXT.md. 

TASK: Execute Sprint 1. 
Write a complete, executable Python script named `frictional_env.py`.
1. Create a custom class `L2FrictionalEnv` inheriting from `gymnasium.Env`.
2. The observation space should be a continuous `Box` representing a simplified Level 2 Order Book (Bid Price, Bid Volume, Ask Price, Ask Volume) and Current Portfolio Position.
3. The action space should be `Discrete(5)`: [0: Hold, 1: Limit Buy, 2: Limit Sell, 3: Market Buy, 4: Market Sell].
4. Implement the `step()` function. Crucially, if the agent selects a Market Order, apply a harsh simulated bid-ask spread penalty to the reward (simulating slippage). If it selects a Limit Order, simulate a probability of NOT getting filled (opportunity cost). 
5. Ensure the state space efficiently utilizes numpy arrays for rapid updates in System RAM.
