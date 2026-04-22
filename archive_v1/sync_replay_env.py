import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import ollama
import json
import re

class SyncReplayEnv(gym.Env):
    """
    Synchronous Replay Environment that steps through a unified L2/News dataset chronologically.
    Integrates LLM semantic parsing for news headlines directly into the RL state space.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, data_path, ticker="SPY", sentiment_decay=0.95):
        super().__init__()
        
        # Load the unified dataset from Sprint 1
        self.df = pd.read_csv(data_path)
        if 'Ticker' in self.df.columns:
            self.df = self.df[self.df['Ticker'] == ticker].reset_index(drop=True)
            
        self.max_steps = len(self.df) - 1
        self.current_step = 0
        self.ticker = ticker
        
        # The factor by which the sentiment score decays towards 0.0 when no news is present
        self.sentiment_decay = sentiment_decay
        self.current_sentiment = 0.0
        
        # Action space: 0: Hold, 1: Limit Buy, 2: Limit Sell, 3: Market Buy, 4: Market Sell
        self.action_space = spaces.Discrete(5)
        
        # Observation space: [Bid, Bid_Size, Ask, Ask_Size, Position, Sentiment_Score]
        high = np.array([np.inf, np.inf, np.inf, np.inf, np.inf, 1.0], dtype=np.float32)
        low = np.array([0.0, 0.0, 0.0, 0.0, -np.inf, -1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        self.state = np.zeros(6, dtype=np.float32)
        
    def _parse_headline_sentiment(self, headline: str) -> float:
        """
        Synchronously calls the local LLM to parse the sentiment of a headline.
        """
        prompt = (
            f"Analyze the following financial headline for the ticker {self.ticker}:\n"
            f"Headline: \"{headline}\"\n\n"
            "Output ONLY a raw JSON payload. Do not include any markdown or explanation. Required schema:\n"
            '{"ticker": "str", "sentiment_score": "float between -1.0 and 1.0", "confidence": "float", "catalyst_type": "str"}'
        )
        
        try:
            # Synchronous LLM call blocking the step until the sentiment is calculated
            response = ollama.chat(model='qwen2.5:3b', messages=[
                {'role': 'user', 'content': prompt}
            ])
            content = response['message']['content']
            
            # Clean formatting
            content = re.sub(r'^```(?:json)?\s*', '', content, flags=re.IGNORECASE)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
            
            parsed_json = json.loads(content)
            return float(parsed_json.get("sentiment_score", 0.0))
        except Exception as e:
            # Fallback to neutral sentiment if the LLM fails to parse
            print(f"[Warning] LLM parse failed: {e}")
            return 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_sentiment = 0.0
        
        row = self.df.iloc[self.current_step]
        
        # Check if the very first row is a news event
        if row.get('Event_Type') == 'News' and pd.notna(row.get('Headline')):
            self.current_sentiment = self._parse_headline_sentiment(row['Headline'])
            
        self.state = np.array([
            row['Bid'], 
            row['Bid_Size'], 
            row['Ask'], 
            row['Ask_Size'], 
            0.0, # Initial Position
            self.current_sentiment
        ], dtype=np.float32)
        
        return np.copy(self.state), {}

    def step(self, action):
        bid_price, bid_vol, ask_price, ask_vol, position, _ = self.state
        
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
            
        # Step chronologically
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        if not terminated:
            row = self.df.iloc[self.current_step]
            
            # Update or decay sentiment
            if row.get('Event_Type') == 'News' and pd.notna(row.get('Headline')):
                # Synchronous block for LLM inference
                self.current_sentiment = self._parse_headline_sentiment(row['Headline'])
            else:
                # Decay towards 0.0 (neutral) over time
                self.current_sentiment *= self.sentiment_decay
                
            self.state = np.array([
                row['Bid'], 
                row['Bid_Size'], 
                row['Ask'], 
                row['Ask_Size'], 
                position,
                self.current_sentiment
            ], dtype=np.float32)
        else:
            self.state[4] = position
            self.state[5] = self.current_sentiment
            
        info = {
            "position": position, 
            "spread": live_spread, 
            "sentiment": self.current_sentiment
        }
        
        return np.copy(self.state), reward, terminated, truncated, info

    def render(self):
        pass
        
    def close(self):
        pass
