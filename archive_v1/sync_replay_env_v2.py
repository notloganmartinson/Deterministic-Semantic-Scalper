import gymnasium as gym
from gymnasium import spaces
import numpy as np
import polars as pl

class SyncReplayEnvV2(gym.Env):
    """
    V2 Synchronous Replay Environment.
    Uses pre-computed Semantic Embeddings and Sentiment Scores directly from 
    the Polars-loaded Parquet dataset, completely decoupling LLM inference 
    from the RL training loop.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, data_path, ticker="XYZ", embedding_dim=2560):
        super().__init__()
        
        # Load the offline pre-computed Parquet dataset using Polars
        print(f"[Env V2] Loading pre-computed dataset from {data_path}...")
        self.df = pl.read_parquet(data_path)
        
        # If dataset contains multiple tickers, filter it
        if "Ticker" in self.df.columns:
            self.df = self.df.filter(pl.col("Ticker") == ticker)
            
        self.max_steps = len(self.df) - 1
        self.current_step = 0
        self.ticker = ticker
        
        # Detect actual embedding dimension from the first non-null row if available
        # Defaulting to 2560 which is Qwen 2.5 3B's hidden state dimension
        first_emb = self.df.filter(pl.col("Semantic_Embedding").is_not_null())
        if len(first_emb) > 0:
            embedding_dim = len(first_emb["Semantic_Embedding"][0])
            
        self.embedding_dim = embedding_dim
        
        # Action space: 0: Hold, 1: Limit Buy, 2: Limit Sell, 3: Market Buy, 4: Market Sell
        self.action_space = spaces.Discrete(5)
        
        # Observation space: 
        # L2 State (4) + Position (1) + Sentiment (1) + Embedding Vector (embedding_dim)
        total_obs_dim = 4 + 1 + 1 + self.embedding_dim
        high = np.array([np.inf] * total_obs_dim, dtype=np.float32)
        low = np.array([-np.inf] * total_obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        self.state = np.zeros(total_obs_dim, dtype=np.float32)
        
    def _construct_state(self, row, position: float) -> np.ndarray:
        """
        Constructs the high-dimensional observation state from the pre-computed row.
        """
        bid = row["Bid"]
        bid_size = row["Bid_Size"]
        ask = row["Ask"]
        ask_size = row["Ask_Size"]
        sentiment = row["Sentiment_Score"]
        
        embedding = row["Semantic_Embedding"]
        if embedding is None:
            embedding = [0.0] * self.embedding_dim
            
        # Concatenate standard features and the raw LLM embedding vector
        features = [bid, bid_size, ask, ask_size, position, sentiment]
        features.extend(embedding)
        
        return np.array(features, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        row = self.df.row(self.current_step, named=True)
        self.state = self._construct_state(row, position=0.0)
        
        return np.copy(self.state), {}

    def step(self, action):
        # Extract the basic state elements
        bid_price = self.state[0]
        ask_price = self.state[2]
        position = self.state[4]
        
        reward = 0.0
        live_spread = max(0.01, ask_price - bid_price) 
        fill_probability = 0.5 
        
        # Execution Engine Logic
        if action == 1: # Limit Buy
            if self.np_random.random() < fill_probability:
                position += 1.0
                reward = 0.01 
            else:
                reward = -0.01 
        elif action == 2: # Limit Sell
            if self.np_random.random() < fill_probability:
                position -= 1.0
                reward = 0.01
            else:
                reward = -0.01
        elif action == 3: # Market Buy
            position += 1.0
            reward = -live_spread
        elif action == 4: # Market Sell
            position -= 1.0
            reward = -live_spread
            
        # Step chronologically (In a real LOB simulator this advances by 1 tick event)
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        if not terminated:
            # We fetch the row in ~O(1) time without blocking on any LLM inference
            row = self.df.row(self.current_step, named=True)
            self.state = self._construct_state(row, position)
        else:
            self.state[4] = position
            
        # We can pass out the pre-computed sentiment purely for logging
        info = {
            "position": position, 
            "spread": live_spread, 
            "sentiment": self.state[5]
        }
        
        return np.copy(self.state), reward, terminated, truncated, info

    def render(self):
        pass
        
    def close(self):
        pass
