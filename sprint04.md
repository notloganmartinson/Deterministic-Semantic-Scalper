SYSTEM INSTRUCTION: Continue integration based on CONTEXT.md.

TASK: Execute Phase C part 2 - Paper Trading Execution via REST API.
1. Modify `hdrl_orchestrator.py` in the `hdrl-portfolio-executioner` directory.
2. Initialize the `alpaca.trading.client.TradingClient` using paper trading API credentials.
3. Replace the terminal logging execution block. When the Risk Gate validates an order and the SAC agent selects `Market Buy` or `Market Sell`, generate an asynchronous REST API call (`client.submit_order`) to the Alpaca Paper trading endpoint.
4. Execute the order using the live `ask_price` (for buys) or `bid_price` (for sells) currently held in the environment's state array. 
5. Log the actual Alpaca API response (Order ID, Status) to the terminal to confirm successful end-to-end routing.
