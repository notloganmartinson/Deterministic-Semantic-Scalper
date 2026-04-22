import gymnasium as gym
from gymnasium import spaces
import numpy as np
import threading
import zmq
import json
import time

class L2FrictionalEnv(gym.Env):
    """
    Custom Environment that follows gym interface for a Frictional L2 Order Book.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self):
        super().__init__()
        
        # Action space: 
        # 0: Hold
        # 1: Limit Buy
        # 2: Limit Sell
        # 3: Market Buy
        # 4: Market Sell
        self.action_space = spaces.Discrete(5)
        
        # Observation space:
        # [Bid Price, Bid Volume, Ask Price, Ask Volume, Current Portfolio Position]
        high = np.array([np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float32)
        low = np.array([0.0, 0.0, 0.0, 0.0, -np.inf], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        # Initialize state variables
        self.current_step = 0
        self.max_steps = 1000
        
        # Initial state: 
        # Bid Price = 100.0, Bid Vol = 10.0, Ask Price = 100.1, Ask Vol = 10.0, Pos = 0.0
        self.state = np.array([100.0, 10.0, 100.1, 10.0, 0.0], dtype=np.float32)
        
        # Setup background thread for live ZMQ quote ingestion
        self.running = True
        self.zmq_thread = threading.Thread(target=self._quote_listener, daemon=True)
        self.zmq_thread.start()

    def _quote_listener(self):
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.connect("tcp://localhost:5556")
        socket.setsockopt_string(zmq.SUBSCRIBE, "") # Subscribe to all

        while self.running:
            try:
                # Use NOBLOCK to occasionally check if self.running is False
                msg = socket.recv_string(flags=zmq.NOBLOCK)
                payload = json.loads(msg)
                
                bid_price = payload.get("bid_price", self.state[0])
                bid_vol = payload.get("bid_size", self.state[1])
                ask_price = payload.get("ask_price", self.state[2])
                ask_vol = payload.get("ask_size", self.state[3])
                
                # Update the first 4 elements, leaving position unchanged
                self.state[0] = float(bid_price)
                self.state[1] = float(bid_vol)
                self.state[2] = float(ask_price)
                self.state[3] = float(ask_vol)
                
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                time.sleep(0.001)
                
        socket.close()
        context.term()
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Instead of completely overwriting the state, we just reset the position to 0
        # to preserve any live prices we've started receiving.
        self.state[4] = 0.0
        
        return np.copy(self.state), {}

    def step(self, action):
        self.current_step += 1
        
        # Extract current state
        bid_price, bid_vol, ask_price, ask_vol, position = self.state
        
        reward = 0.0
        
        # Spread penalty dynamically calculated from live state
        live_spread = max(0.0, ask_price - bid_price)
        market_spread_penalty = live_spread  # Use live spread as slippage penalty
        
        fill_probability = 0.5        # Limit order fill prob
        
        # Action logic
        if action == 0:
            # Hold
            pass
            
        elif action == 1:
            # Limit Buy
            if self.np_random.random() < fill_probability:
                # Filled at bid price
                position += 1.0
                reward = 0.01 # Small reward for successful passive execution
            else:
                # Opportunity cost penalty
                reward = -0.01 
                
        elif action == 2:
            # Limit Sell
            if self.np_random.random() < fill_probability:
                # Filled at ask price
                position -= 1.0
                reward = 0.01
            else:
                # Opportunity cost penalty
                reward = -0.01
                
        elif action == 3:
            # Market Buy
            position += 1.0
            reward = -market_spread_penalty
            
        elif action == 4:
            # Market Sell
            position -= 1.0
            reward = -market_spread_penalty
            
        # Update internal state position
        self.state[4] = position
        
        # Return a copy of the state to avoid threading mutation issues on the array
        state_copy = np.copy(self.state)
        
        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        info = {"position": position}
        
        return state_copy, reward, terminated, truncated, info

    def render(self):
        pass
        
    def close(self):
        self.running = False
        if self.zmq_thread.is_alive():
            self.zmq_thread.join(timeout=1.0)
