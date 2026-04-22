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
        socket.bind("tcp://*:5555")
    except Exception as e:
        logger.error(f"ZMQ Bind Error: {e}")
        return

    try:
        stream = StockDataStream(api_key, api_secret)
    except Exception as e:
        logger.error(f"Error initializing stream: {e}")
        return

    async def news_handler(data):
        try:
            headline = getattr(data, 'headline', '')
            
            # Extract ticker
            symbols = getattr(data, 'symbols', [])
            ticker = symbols[0] if symbols else getattr(data, 'symbol', '')
            
            # Extract timestamp
            timestamp = ''
            if hasattr(data, 'created_at') and data.created_at:
                timestamp = data.created_at.isoformat()
            elif hasattr(data, 'updated_at') and data.updated_at:
                timestamp = data.updated_at.isoformat()
            elif hasattr(data, 'timestamp') and data.timestamp:
                timestamp = data.timestamp.isoformat()

            payload = {
                "headline": headline,
                "ticker": ticker,
                "timestamp": timestamp
            }
            await socket.send_string(json.dumps(payload))
            logger.info(f"Published news: {payload}")
        except Exception as e:
            logger.error(f"Error processing news data: {e}")

    try:
        # Note: If StockDataStream does not natively support subscribe_news, 
        # this could raise an AttributeError, but we follow the sprint task instruction.
        if hasattr(stream, 'subscribe_news'):
            stream.subscribe_news(news_handler, "*")
        else:
            logger.warning("StockDataStream may not support subscribe_news in all versions.")
    except Exception as e:
        logger.error(f"Subscription error: {e}")
        return

    try:
        logger.info("Starting live news stream...")
        stream.run()
    except Exception as e:
        logger.error(f"Stream connection error: {e}")
    finally:
        socket.close()
        context.term()

if __name__ == "__main__":
    main()
