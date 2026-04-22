import asyncio
import zmq
import zmq.asyncio
import json
import random
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def main():
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PUB)
    
    port = 5556
    socket.bind(f"tcp://*:{port}")
    logging.info(f"Mock Live Quote Stream started on tcp://*:{port}")
    
    # Wait a moment for subscribers to connect
    await asyncio.sleep(1)

    # Base state for SPY and QQQ
    state = {
        "SPY": {"price": 500.0, "spread": 0.05, "vol": 100.0},
        "QQQ": {"price": 400.0, "spread": 0.08, "vol": 80.0}
    }

    try:
        while True:
            for ticker, data in state.items():
                # Random walk for price
                price_change = random.gauss(0, 0.1)
                data["price"] += price_change
                
                # Dynamic spread
                spread = max(0.01, data["spread"] + random.gauss(0, 0.01))
                
                # Random volumes
                bid_size = max(1.0, data["vol"] + random.gauss(0, 10.0))
                ask_size = max(1.0, data["vol"] + random.gauss(0, 10.0))
                
                bid_price = round(data["price"] - (spread / 2), 2)
                ask_price = round(data["price"] + (spread / 2), 2)

                payload = {
                    "ticker": ticker,
                    "bid_price": bid_price,
                    "bid_size": round(bid_size, 2),
                    "ask_price": ask_price,
                    "ask_size": round(ask_size, 2)
                }
                
                # The environment listener expects raw JSON (no topic prefix)
                await socket.send_string(json.dumps(payload))
                
                logging.info(f"Published Mock Quote: {ticker} | Bid: {bid_price} ({bid_size}) | Ask: {ask_price} ({ask_size})")

            # High frequency quote updates (e.g., 10 times a second)
            await asyncio.sleep(0.1)
            
    except asyncio.CancelledError:
        logging.info("Shutting down Mock Quote Stream...")
    finally:
        socket.close()
        context.term()

if __name__ == "__main__":
    asyncio.run(main())
