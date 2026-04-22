import gymnasium as gym
from gymnasium import spaces
import numpy as np
import polars as pl
import sys
import os

# Ensure the compiled Cython module can be found
sys.path.append(os.path.join(os.path.dirname(__file__)))
try:
    from c_matching_engine import MatchingEngine
except ImportError as e:
    print(f"Failed to import Cython MatchingEngine: {e}")
    # Fallback could go here if needed

class SyncReplayEnvV3(gym.Env):
    """
    V3 Synchronous Replay Environment.
    - Decoupled LLM embeddings (from V2).
    - Cython Matching Engine for ultra-low latency.
    - Probabilistic Latency Queue (5-15ms realistic delays).
    - Computes `time_since_news` feature dynamically.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, data_path, ticker="XYZ", embedding_dim=2048, latency_ms=10.0):
        super().__init__()
        
        print(f"[Env V3] Loading pre-computed dataset from {data_path}...")
        df = pl.read_parquet(data_path)
        
        if "Ticker" in df.columns:
            df = df.filter(pl.col("Ticker") == ticker)
            
        self.max_steps = len(df) - 1
        self.current_step = 0
        self.ticker = ticker
        
        # We extract all columns into fast numpy arrays for microsecond step() times
        print("[Env V3] Extracting Polars columns into NumPy arrays for O(1) step access...")
        
        # Convert Timestamp to epoch milliseconds
        self.timestamps_ms = (df['Timestamp'].dt.epoch(time_unit='us') / 1000.0).to_numpy()
        self.bids = df['Bid'].to_numpy()
        self.bid_sizes = df['Bid_Size'].to_numpy()
        self.asks = df['Ask'].to_numpy()
        self.ask_sizes = df['Ask_Size'].to_numpy()
        self.sentiments = df['Sentiment_Score'].to_numpy()
        
        # Event type boolean array (1 for News, 0 otherwise) for fast time_since_news calculation
        self.is_news = (df['Event_Type'] == 'News').to_numpy()
        
        # Handle embeddings
        if 'Semantic_Embedding' in df.columns and df['Semantic_Embedding'][0] is not None:
            self.embeddings = np.vstack(df['Semantic_Embedding'].to_numpy())
            embedding_dim = self.embeddings.shape[1]
        else:
            self.embeddings = np.zeros((len(df), embedding_dim), dtype=np.float32)
            
        self.embedding_dim = embedding_dim
        
        # Cython Matching Engine (with latency simulation)
        self.matching_engine = MatchingEngine(latency_ms=latency_ms)
        
        # State tracking
        self.current_position = 0.0
        self.last_news_timestamp_ms = self.timestamps_ms[0] # Default to first tick
        
        # Action space: 0: Hold, 1: Limit Buy, 2: Limit Sell, 3: Market Buy, 4: Market Sell
        self.action_space = spaces.Discrete(5)
        
        # Observation space: 
        # L2 State (4) + Position (1) + Sentiment (1) + Time_Since_News (1) + Embedding Vector (embedding_dim)
        total_obs_dim = 4 + 1 + 1 + 1 + self.embedding_dim
        high = np.array([np.inf] * total_obs_dim, dtype=np.float32)
        low = np.array([-np.inf] * total_obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        self.state = np.zeros(total_obs_dim, dtype=np.float32)
        
    def _construct_state(self, step_idx: int) -> np.ndarray:
        """
        Constructs the high-dimensional observation state from raw numpy arrays in O(1) time.
        """
        bid = self.bids[step_idx]
        bid_size = self.bid_sizes[step_idx]
        ask = self.asks[step_idx]
        ask_size = self.ask_sizes[step_idx]
        sentiment = self.sentiments[step_idx]
        current_ts = self.timestamps_ms[step_idx]
        
        # Update last news timestamp dynamically
        if self.is_news[step_idx]:
            self.last_news_timestamp_ms = current_ts
            
        time_since_news_ms = max(0.0, current_ts - self.last_news_timestamp_ms)
        
        embedding = self.embeddings[step_idx]
        
        # Concatenate standard features and the raw LLM embedding vector
        features = np.empty(7 + self.embedding_dim, dtype=np.float32)
        features[0] = bid
        features[1] = bid_size
        features[2] = ask
        features[3] = ask_size
        features[4] = self.current_position
        features[5] = sentiment
        features[6] = time_since_news_ms
        features[7:] = embedding
        
        return features

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_position = 0.0
        self.last_news_timestamp_ms = self.timestamps_ms[0]
        self.matching_engine.reset()
        
        self.state = self._construct_state(self.current_step)
        
        return np.copy(self.state), {}

    def step(self, action):
        
        # Current L2 snapshot for execution
        bid_price = self.bids[self.current_step]
        ask_price = self.asks[self.current_step]
        current_ts = self.timestamps_ms[self.current_step]
        
        # Fast matching engine execution with latency queue simulation via Cython
        new_position, reward = self.matching_engine.process_step(
            current_ts, action, bid_price, ask_price, self.current_position
        )
        
        self.current_position = new_position
        
        # Step chronologically
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        if not terminated:
            self.state = self._construct_state(self.current_step)
        else:
            self.state[4] = self.current_position
            
        info = {
            "position": self.current_position, 
            "sentiment": self.state[5],
            "time_since_news_ms": self.state[6]
        }
        
        return np.copy(self.state), reward, terminated, truncated, info

    def render(self):
        pass
        
    def close(self):
        pass
