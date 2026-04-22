# MORNINGSTAR PROTOTYPE: AST REPO MAP

SYSTEM INSTRUCTIONS:
1. LOGIC OMITTED: Functions are NOT empty. Implementations are abstracted for context efficiency.
2. READ/WRITE PROTOCOL: Do NOT hallucinate modifications without the source file.
3. PRECISION: Use exact class, function, and file names from this map.

---

## PYTHON ARCHITECTURE
```python

# hdrl-executioner/macro_xlstm.py
class ExponentialLSTMCell: # Custom LSTM Cell modified with an exponential activation on the cell state updates
    def __init__(self, input_size, hidden_size):
    def reset_parameters(self):
    def forward(self, input_t, hx):
class MacroStrategist: # High-Level Strategist: xLSTM-TS Architecture
    def __init__(self, input_features, hidden_size, num_assets):
    def forward(self, x): # x shape: (batch_size, seq_len, features)

# hdrl-executioner/train_hdrl.py
class ReplayBuffer:
    def __init__(self, capacity):
    def push(self, state, action, reward, next_state, done):
    def sample(self, batch_size):
    def __len__(self):
def train_sac_offline():

# hdrl-executioner/historical_frictional_env.py
class HistoricalFrictionalEnv: # Offline training environment that reads from historical CSV data.
    def __init__(self, data_path, ticker):
    def reset(self, seed, options):
    def step(self, action):
    def render(self):
    def close(self):

# hdrl-executioner/micro_sac.py
class SACDiscreteActor: # Low-Level Executioner: Soft Actor-Critic (SAC) Actor Network
    def __init__(self, state_dim, target_weights_dim, num_actions, hidden_dim):
    def forward(self, x): # Standard forward pass.
    def get_action_probs(self, l2_state, target_weights): # Inference method used during live execution.

# hdrl-executioner/frictional_env.py
class L2FrictionalEnv: # Custom Environment that follows gym interface for a Frictional L2 Order Book.
    def __init__(self):
    def _quote_listener(self):
    def reset(self, seed, options):
    def step(self, action):
    def render(self):
    def close(self):

# hdrl-portfolio-executioner/live_quote_stream.py
def main():

# hdrl-portfolio-executioner/download_historical_data.py
def generate_historical_data():

# semantic_scalper/core_bus.py
def check_iml_risk(json_payload, account_equity, position_size) -> bool:

# deterministic-semantic-scalper/live_alpaca_news.py
def main():
```
