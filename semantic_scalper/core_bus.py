import asyncio
import zmq
import zmq.asyncio
import random
import time
import json
import logging
import re
from ollama import AsyncClient

# Configure clean, timestamped logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S.%f')

TICKERS = ["AAPL", "TSLA", "NVDA", "MSFT", "GOOGL"]
HEADLINES = [
    "Quarterly earnings exceed expectations.",
    "CEO announces surprise resignation.",
    "New product line revealed at keynote.",
    "Regulatory probe initiated by SEC.",
    "Merger talks stall after valuation dispute.",
    "Supply chain issues disrupt manufacturing.",
    "Major security vulnerability patched.",
    "Analysts upgrade price target.",
    "Revolutionary new AI chip promises 1000x performance, sending stock soaring exponentially."
]

async def mock_exchange(port: int):
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(f"tcp://*:{port}")
    
    logging.info(f"[mock_exchange] Bound PUB socket to tcp://*:{port}")
    
    # Allow some time for subscriber to connect
    await asyncio.sleep(1)

    while True:
        ticker = random.choice(TICKERS)
        headline = random.choice(HEADLINES)
        
        # We simulate the exact time the message was "created" at the exchange
        timestamp = time.time()
        
        message = {
            "ticker": ticker,
            "headline": headline,
            "timestamp": timestamp
        }
        
        # Send topic as ticker, then the payload
        await socket.send_string(f"{ticker} {json.dumps(message)}")
        logging.info(f"[mock_exchange] Published: {ticker} - {headline}")
        
        # Broadcast every 0.5 to 2.5 seconds
        sleep_time = random.uniform(0.5, 2.5)
        await asyncio.sleep(sleep_time)

def check_iml_risk(json_payload: dict, account_equity: float, position_size: float) -> bool:
    try:
        sentiment_score = float(json_payload.get("sentiment_score", 0.0))
    except (ValueError, TypeError):
        sentiment_score = 0.0
        
    if sentiment_score > 0.80:
        # Assume standard margin requirement (50%)
        margin_required = position_size * 0.50
        margin_deficit = max(0, margin_required - account_equity)
        max_allowed_deficit = min(account_equity * 0.05, 1000)
        margin_buffer = account_equity - margin_required
        
        if margin_deficit > max_allowed_deficit:
            logging.warning(f"🚨 [REJECTED BY RISK GATE] Margin deficit (${margin_deficit:.2f}) exceeds max allowed (${max_allowed_deficit:.2f}). Margin buffer: ${margin_buffer:.2f}")
            return False
        else:
            logging.info(f"✅ [CLEARED FOR EXECUTION] Margin buffer: ${margin_buffer:.2f} (No critical margin deficit)")
            return True
    return False

async def route_execution(ticker: str, size: float, start_time: float):
    await asyncio.sleep(0.001)
    total_latency_ms = (time.time() - start_time) * 1000.0
    logging.info(f"\033[92m\033[1m🚀 [TRADE EXECUTED] {ticker} | Size: ${size:.2f} | Total Pipeline Latency: {total_latency_ms:.3f} ms\033[0m")

async def process_message(ticker: str, headline: str, start_time: float):
    logging.info("[OLLAMA] Routing headline to Qwen 3B for semantic parsing...")
    prompt = (
        f"Analyze the following financial headline for the ticker {ticker}:\n"
        f"Headline: \"{headline}\"\n\n"
        "Output ONLY a raw JSON payload. Do not include any markdown or explanation. Required schema:\n"
        '{"ticker": "str", "sentiment_score": "float between -1.0 and 1.0", "confidence": "float", "catalyst_type": "str"}'
    )
    
    try:
        response = await AsyncClient().chat(model='qwen2.5:3b', messages=[
            {'role': 'user', 'content': prompt}
        ])
        content = response['message']['content']
        
        # Clean the LLM response programmatically (strip markdown formatting)
        content = re.sub(r'^```(?:json)?\s*', '', content, flags=re.IGNORECASE)
        content = re.sub(r'\s*```$', '', content)
        content = content.strip()
        
        parsed_json = json.loads(content)
        logging.info(f"[OLLAMA] Parsed JSON: {parsed_json}")
        
        sentiment_score = float(parsed_json.get("sentiment_score", 0.0))
        if sentiment_score >= 0.90 and alpha_socket:
            await alpha_socket.send_string(f"ALPHA_SIGNAL {json.dumps(parsed_json)}")
            logging.info(f"[ALPHA_SIGNAL] Published high sentiment signal for {ticker}")
        
        # Sprint 3: Deterministic Risk Gate
        position_size = 5000.0
        is_cleared = check_iml_risk(parsed_json, account_equity=30000.0, position_size=position_size)
        
        # Sprint 4: Execution Routing
        if is_cleared:
            await route_execution(ticker, position_size, start_time)
            
    except json.JSONDecodeError as e:
        logging.error(f"[OLLAMA] JSONDecodeError: {e} - Raw output: {content}")
    except Exception as e:
        logging.error(f"[OLLAMA] Error during LLM processing: {e}")

async def ingestion_engine(port: int):
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.SUB)
    socket.connect(f"tcp://127.0.0.1:{port}")
    
    # Subscribe to all topics
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    
    logging.info(f"[ingestion_engine] Connected SUB socket to tcp://127.0.0.1:{port}")

    while True:
        raw_msg = await socket.recv_string()
        receive_time = time.time()
        
        # Split topic and payload
        try:
            topic, payload_str = raw_msg.split(" ", 1)
            payload = json.loads(payload_str)
            
            publish_time = payload["timestamp"]
            # Calculate latency in milliseconds
            latency_ms = (receive_time - publish_time) * 1000.0
            
            logging.info(f"[ingestion_engine] Received: [{topic}] {payload['headline']} | Latency: {latency_ms:.3f} ms")
            
            # Dispatch processing as a background task so we don't block the loop
            asyncio.create_task(process_message(topic, payload['headline'], receive_time))
        except Exception as e:
            logging.error(f"[ingestion_engine] Error processing message: {e}")

alpha_socket = None

async def main():
    global alpha_socket
    context = zmq.asyncio.Context.instance()
    alpha_socket = context.socket(zmq.PUB)
    alpha_socket.bind("tcp://*:5557")
    
    port = 5555
    # Run subscriber concurrently
    await asyncio.gather(
        ingestion_engine(port)
    )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Shutting down core bus...")
