import asyncio
import zmq
import zmq.asyncio
import json
import time
import random
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

TICKERS = ["SPY", "QQQ", "AAPL", "TSLA", "NVDA"]
HEADLINES = [
    "Inflation data shows unexpected cooling, markets rally.",
    "Federal Reserve signals potential rate cut in upcoming quarter.",
    "Major tech firm announces breakthrough in quantum computing.",
    "Supply chain disruptions ease, boosting manufacturing sector.",
    "Earnings report crushes estimates, stock surges 15% pre-market.",
    "CEO steps down amidst accounting scandal, shares plummet.",
    "New regulatory framework proposed for digital assets.",
    "Global energy prices stabilize as production increases.",
    "Company X acquires Competitor Y in a massive multi-billion dollar deal.",
    "Unexpected earnings miss triggers massive sell-off."
]

async def main():
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PUB)
    
    port = 5555
    socket.bind(f"tcp://*:{port}")
    logging.info(f"Mock Live News Stream started on tcp://*:{port}")
    
    # Wait a moment for subscribers to connect
    await asyncio.sleep(1)

    try:
        while True:
            ticker = random.choice(TICKERS)
            headline = random.choice(HEADLINES)
            
            # To trigger the Alpha Signal more frequently during testing, 
            # let's occasionally inject a guaranteed highly positive headline.
            if random.random() < 0.2:
                headline = f"Revolutionary breakthrough guarantees massive exponential profit growth for {ticker}!"
            
            payload = {
                "headline": headline,
                "ticker": ticker,
                "timestamp": time.time()
            }
            
            # core_bus.py expects the topic (ticker) separated by a space from the JSON payload
            msg = f"{ticker} {json.dumps(payload)}"
            await socket.send_string(msg)
            
            logging.info(f"Published Mock News: {ticker} - {headline}")
            
            # Simulate sporadic news arrival (e.g., every 2 to 10 seconds)
            await asyncio.sleep(random.uniform(2.0, 10.0))
            
    except asyncio.CancelledError:
        logging.info("Shutting down Mock News Stream...")
    finally:
        socket.close()
        context.term()

if __name__ == "__main__":
    asyncio.run(main())
