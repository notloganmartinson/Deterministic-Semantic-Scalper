import asyncio
import os
import torch
import numpy as np
import json

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# Import components from previous sprints
from sync_replay_env import SyncReplayEnv
from macro_xlstm import MacroStrategist
from micro_sac import SACDiscreteActor

async def run_hdrl_system():
    print("Initializing HDRL System 3 Orchestrator...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize Alpaca Trading Client
    api_key = os.getenv("APCA_API_KEY_ID")
    api_secret = os.getenv("APCA_API_SECRET_KEY")
    trading_client = None
    if api_key and api_secret:
        trading_client = TradingClient(api_key, api_secret, paper=True)
        print("Alpaca Paper Trading Client Initialized.")
    else:
        print("Warning: Alpaca credentials not found in env. Trading disabled.")

    # Initialize environment
    env = SyncReplayEnv(data_path="/mnt/storage/morningstar_pitch/test_output.csv", ticker="XYZ")
    state, _ = env.reset()
    
    # Initialize Macro Agent (High-Level Strategist)
    FEATURES = 16 # Includes sentiment score natively
    HIDDEN_SIZE_MACRO = 64
    NUM_ASSETS = 5
    macro_agent = MacroStrategist(FEATURES, HIDDEN_SIZE_MACRO, NUM_ASSETS).to(device)
    macro_agent.eval()
    
    # Initialize Micro Agent (Low-Level Executioner)
    STATE_DIM = 6 # Includes sentiment score natively
    TARGET_WEIGHTS_DIM = 5
    NUM_ACTIONS = 5
    HIDDEN_SIZE_MICRO = 64
    micro_agent = SACDiscreteActor(STATE_DIM, TARGET_WEIGHTS_DIM, NUM_ACTIONS, HIDDEN_SIZE_MICRO).to(device)
    micro_agent.eval()
    
    # Orchestration Parameters
    TOTAL_ITERATIONS = 150
    MACRO_INTERVAL = 50
    ACCOUNT_EQUITY = 30000.0
    IML_LIMIT = min(0.05 * ACCOUNT_EQUITY, 1000.0) # $1000.0
    
    # Deterministic margin proxy for the IML Risk Gate simulation
    MARGIN_PER_UNIT = 15500.0
    
    # Dummy current target weights
    current_target_weights = torch.ones(1, NUM_ASSETS).to(device) / NUM_ASSETS
    
    print(f"Starting async execution loop ({TOTAL_ITERATIONS} iterations)...\n")
    
    for i in range(1, TOTAL_ITERATIONS + 1):
        
        current_ticker = "XYZ" # Default ticker
        
        # 1. Macro Agent Execution (Every 50 iterations, simulating 5-min intervals)
        if i % MACRO_INTERVAL == 1 or i == 1:
            # Simulate 100 sequences of 16 features (Macro economic data + sentiment natively)
            dummy_macro_input = torch.randn(1, 100, FEATURES, device=device)
            with torch.no_grad():
                current_target_weights = macro_agent(dummy_macro_input)
            
            weights_str = ", ".join([f"{w:.2f}" for w in current_target_weights[0].cpu().numpy()])
            print(f"\n[{i:03d}] [MACRO] New Allocation Target: [{weights_str}]")
        
        # 2. Micro Agent Execution (Every 1 iteration, simulating 1-second intervals)
        # Prepare state tensor
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Get action probabilities from SAC Actor
        with torch.no_grad():
            action_probs = micro_agent.get_action_probs(state_tensor, current_target_weights)
        
        probs = action_probs[0].cpu().numpy()
        probs /= probs.sum() # Ensure strict normalization
        action = np.random.choice(NUM_ACTIONS, p=probs)
        
        # Force a market order occasionally for testing the IML gate if it doesn't naturally happen
        if i % 10 == 0:
            action = 3 # Market Buy
            
        actions = ["Hold", "Limit Buy", "Limit Sell", "Market Buy", "Market Sell"]
        action_name = actions[action]
        
        # 3. IML Risk Gate Enforcement
        position = state[4]
        proposed_action = action
        iml_status = "N/A"
        
        if proposed_action in [3, 4]: # Market Buy or Market Sell
            direction = 1 if proposed_action == 3 else -1
            new_position = position + direction
            new_margin_required = abs(new_position) * MARGIN_PER_UNIT
            margin_deficit = max(0.0, new_margin_required - ACCOUNT_EQUITY)
            
            if margin_deficit > IML_LIMIT:
                proposed_action = 0 # Force to Hold
                action_name = f"Hold (IML Gate Blocked {actions[action]})"
                iml_status = f"BLOCKED! Deficit ${margin_deficit:.2f} > ${IML_LIMIT:.2f}"
            else:
                iml_status = f"Cleared. Deficit ${margin_deficit:.2f} <= ${IML_LIMIT:.2f}"
                
                # Execute the order asynchronously using Alpaca Paper Trading REST API
                if trading_client:
                    side = OrderSide.BUY if proposed_action == 3 else OrderSide.SELL
                    exec_price = state[2] if proposed_action == 3 else state[0] # Ask for buy, Bid for sell
                    
                    req = MarketOrderRequest(
                        symbol=current_ticker,
                        qty=1,
                        side=side,
                        time_in_force=TimeInForce.DAY
                    )
                    
                    def submit_trade():
                        try:
                            order = trading_client.submit_order(order_data=req)
                            print(f"\n\t--> [REST API] Order Submitted: ID {order.id} | Status: {order.status} | Symbol: {order.symbol} | Est. Price: ${exec_price:.2f}")
                        except Exception as e:
                            print(f"\n\t--> [REST API ERROR] {e}")
                            
                    # Run the synchronous API call in a background thread so it doesn't block the loop
                    asyncio.get_event_loop().run_in_executor(None, submit_trade)

        # 4. Environment Step
        next_state, reward, terminated, truncated, info = env.step(proposed_action)
        
        # Determine logged slippage based on the action successfully passed to the environment
        slippage = "$0.00"
        if proposed_action in [3, 4]:
            slippage = "$0.05"
            
        print(f"[{i:03d}] [MICRO] Action: {action_name:<35} | Slippage: {slippage:<5} | IML Gate: {iml_status} | Sentiment: {info['sentiment']:.2f}")
        
        state = next_state
        
        if terminated or truncated:
            print("Environment terminated. Resetting...")
            state, _ = env.reset()
            
        # Simulate time passing
        await asyncio.sleep(0.01)

if __name__ == "__main__":
    asyncio.run(run_hdrl_system())
