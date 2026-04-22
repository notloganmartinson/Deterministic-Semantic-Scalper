import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class HistoricalFrictionalEnv(gym.Env):
    """
    Offline training environment that reads from historical CSV data.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, data_path, ticker="SPY"):
        super().__init__()
        
        # Load historical data
        self.df = pd.read_csv(data_path)
        # Filter to just the ticker we want to train on this episode
        self.df = self.df[self.df['Ticker'] == ticker].reset_index(drop=True)
        
        self.max_steps = len(self.df) - 1
        self.current_step = 0
        
        # Action space: Hold, Limit Buy, Limit Sell, Market Buy, Market Sell
        self.action_space = spaces.Discrete(5)
        
        # Observation: [Bid Price, Bid Volume, Ask Price, Ask Volume, Position]
        high = np.array([np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float32)
        low = np.array([0.0, 0.0, 0.0, 0.0, -np.inf], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        self.state = np.zeros(5, dtype=np.float32)
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Load first row of data
        row = self.df.iloc[self.current_step]
        self.state = np.array([
            row['bid_price'], 
            row['bid_size'], 
            row['ask_price'], 
            row['ask_size'], 
            0.0 # Starting position
        ], dtype=np.float32)
        
        return np.copy(self.state), {}

    def step(self, action):
        
        # Current state before action
        bid_price, bid_vol, ask_price, ask_vol, position = self.state
        
        reward = 0.0
        live_spread = max(0.01, ask_price - bid_price) # Calculate spread penalty dynamically
        
        fill_probability = 0.5 
        
        # Action logic
        if action == 0:
            pass # Hold
        elif action == 1:
            # Limit Buy
            if self.np_random.random() < fill_probability:
                position += 1.0
                reward = 0.01 # Small reward for passive execution
            else:
                reward = -0.01 # Opportunity cost
        elif action == 2:
            # Limit Sell
            if self.np_random.random() < fill_probability:
                position -= 1.0
                reward = 0.01
            else:
                reward = -0.01
        elif action == 3:
            # Market Buy
            position += 1.0
            reward = -live_spread
        elif action == 4:
            # Market Sell
            position -= 1.0
            reward = -live_spread
            
        # Step forward in time
        self.current_step += 1
        
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # Load next state
        if not terminated:
            row = self.df.iloc[self.current_step]
            self.state = np.array([
                row['bid_price'], 
                row['bid_size'], 
                row['ask_price'], 
                row['ask_size'], 
                position
            ], dtype=np.float32)
        else:
            self.state[4] = position # Just update position if we are at the end
            
        info = {"position": position, "spread": live_spread}
        
        return np.copy(self.state), reward, terminated, truncated, info

    def render(self):
        pass
        
    def close(self):
        pass
