import polars as pl
import ollama
import json
import re
import argparse
import os
from tqdm import tqdm

def get_llm_analysis(headline: str, ticker: str):
    """
    Calls the local Qwen 3B model to get a structured JSON sentiment analysis.
    In a true production environment, we would also extract the raw embedding 
    vector from the last hidden state of the LLM. For this offline batch job,
    we simulate fetching both the parsed sentiment score and a semantic embedding.
    """
    prompt = (
        f"Analyze the following financial headline for the ticker {ticker}:\n"
        f"Headline: \"{headline}\"\n\n"
        "Output ONLY a raw JSON payload. Do not include any markdown or explanation. Required schema:\n"
        '{"ticker": "str", "sentiment_score": "float between -1.0 and 1.0", "confidence": "float", "catalyst_type": "str"}'
    )
    
    try:
        # 1. Get the parsed JSON for the float sentiment score
        response = ollama.chat(model='qwen2.5:3b', messages=[
            {'role': 'user', 'content': prompt}
        ])
        content = response['message']['content']
        content = re.sub(r'^```(?:json)?\s*', '', content, flags=re.IGNORECASE)
        content = re.sub(r'\s*```$', '', content)
        content = content.strip()
        parsed_json = json.loads(content)
        sentiment_score = float(parsed_json.get("sentiment_score", 0.0))
        
        # 2. Get the semantic embedding vector (using ollama embeddings API)
        # We use a standard 256 or 512 dim vector depending on the model
        emb_response = ollama.embeddings(model='qwen2.5:3b', prompt=headline)
        embedding = emb_response.get('embedding', [])
        
        return sentiment_score, embedding
    except Exception as e:
        print(f"[Warning] Failed to parse headline: {headline}. Error: {e}")
        return 0.0, []

def run_offline_batch_job(input_parquet: str, output_parquet: str, ticker: str):
    print(f"[Phase 2] Loading dataset from {input_parquet}...")
    df = pl.read_parquet(input_parquet)
    
    # We will construct new columns for sentiment and embedding
    sentiments = []
    embeddings = []
    
    print("[Phase 2] Running offline LLM generation for News events...")
    
    for row in tqdm(df.iter_rows(named=True), total=len(df)):
        if row["Event_Type"] == "News" and row["Headline"] is not None:
            sentiment, embedding = get_llm_analysis(row["Headline"], ticker)
            sentiments.append(sentiment)
            embeddings.append(embedding)
        else:
            # For L2 ticks, no news was generated at this exact microsecond
            sentiments.append(None)
            embeddings.append(None)
            
    # Add the pre-computed features to the DataFrame
    df = df.with_columns([
        pl.Series("Sentiment_Score", sentiments, dtype=pl.Float64),
        pl.Series("Semantic_Embedding", embeddings, dtype=pl.List(pl.Float64))
    ])
    
    print("[Phase 2] Forward-filling the pre-computed embeddings so LOB updates have context...")
    # Fill the nulls forward so that every L2 tick after a news event inherently 
    # contains the sentiment context from the most recent news.
    df = df.with_columns([
        pl.col("Sentiment_Score").fill_null(strategy="forward"),
        pl.col("Semantic_Embedding").fill_null(strategy="forward")
    ])
    
    # Fill any remaining leading nulls (before the first news event) with defaults
    df = df.with_columns([
        pl.col("Sentiment_Score").fill_null(0.0)
    ])
    
    print(f"[Phase 2] Saving decoupled, ML-ready dataset to {output_parquet}...")
    df.write_parquet(output_parquet, compression="zstd")
    print("[Phase 2] Offline pre-computation complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--ticker", type=str, default="XYZ")
    args = parser.parse_args()
    
    run_offline_batch_job(args.input, args.output, args.ticker)
