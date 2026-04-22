SYSTEM INSTRUCTION: You are an expert AI/ML Quantitative Engineer integrating System 1 and System 3 as defined in CONTEXT.md. 

TASK: Execute Phase A - Live Data Ingestion.
1. In the `deterministic-semantic-scalper` directory, write a new script named `live_alpaca_news.py`. Use the `alpaca.data.live.StockDataStream` class to connect to the news WebSocket. Extract the headline, ticker, and UTC timestamp. Publish this as a JSON string to a ZeroMQ PUB socket bound to `tcp://*:5555`.
2. In the `hdrl-portfolio-executioner` directory, write a new script named `live_quote_stream.py`. Use the same Alpaca stream class to subscribe to live equity quotes for SPY and QQQ. Extract `bid_price`, `bid_size`, `ask_price`, and `ask_size`. Publish this payload to a ZeroMQ PUB socket bound to `tcp://*:5556`.
3. Ensure both scripts use environment variables `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` and include robust connection error handling.
