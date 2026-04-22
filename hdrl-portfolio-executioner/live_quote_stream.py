import json
import os
import zmq
import zmq.asyncio
import logging
from alpaca.data.live import StockDataStream

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    api_key = os.getenv("APCA_API_KEY_ID")
    api_secret = os.getenv("APCA_API_SECRET_KEY")

    if not api_key or not api_secret:
        logger.error("Alpaca API credentials missing in environment variables.")
        return

    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PUB)
    
    try:
        socket.bind("tcp://*:5556")
    except Exception as e:
        logger.error(f"ZMQ Bind Error: {e}")
        return

    try:
        stream = StockDataStream(api_key, api_secret)
    except Exception as e:
        logger.error(f"Error initializing stream: {e}")
        return

    async def quote_handler(data):
        try:
            payload = {
                "ticker": getattr(data, 'symbol', ''),
                "bid_price": float(getattr(data, 'bid_price', 0.0)),
                "bid_size": float(getattr(data, 'bid_size', 0.0)),
                "ask_price": float(getattr(data, 'ask_price', 0.0)),
                "ask_size": float(getattr(data, 'ask_size', 0.0))
            }
            await socket.send_string(json.dumps(payload))
            logger.info(f"Published quote: {payload}")
        except Exception as e:
            logger.error(f"Error processing quote data: {e}")

    try:
        stream.subscribe_quotes(quote_handler, "SPY", "QQQ")
    except Exception as e:
        logger.error(f"Subscription error: {e}")
        return

    try:
        logger.info("Starting live quote stream...")
        stream.run()
    except Exception as e:
        logger.error(f"Stream connection error: {e}")
    finally:
        socket.close()
        context.term()

if __name__ == "__main__":
    main()
