import yfinance as yf
import pandas as pd
import numpy as np
import os
import random

# Create directory if it doesn't exist
os.makedirs('hdrl-portfolio-executioner/data', exist_ok=True)

TICKERS = ["SPY", "QQQ", "AAPL"]

def generate_historical_data():
    print(f"Downloading 60 days of 5-minute historical data for {TICKERS}...")
    
    all_data = []
    
    for ticker in TICKERS:
        print(f"Processing {ticker}...")
        try:
            # Download 60 days of 5m data (max allowed by yfinance for intraday)
            df = yf.download(ticker, period="60d", interval="5m", progress=False)
            
            if df.empty:
                print(f"Warning: No data downloaded for {ticker}")
                continue
                
            # If the dataframe has MultiIndex columns (which yfinance sometimes returns for single tickers now), flatten it
            if isinstance(df.columns, pd.MultiIndex):
                # Select the ticker level or drop it
                try:
                    df = df.xs(ticker, level=1, axis=1)
                except KeyError:
                    # In case the structure is different, just use the first level
                    df.columns = df.columns.get_level_values(0)

            df = df.reset_index()
            df['Ticker'] = ticker
            
            # Synthesize approximate Level 1 Order Book data since yfinance only gives OHLC
            # Assuming a tight spread for SPY/QQQ/AAPL. We use the 'Close' price as the mid-price.
            
            # Spread simulation: Base spread + some noise based on volatility
            if ticker in ["SPY", "QQQ"]:
                base_spread = 0.05
            else:
                base_spread = 0.02
                
            # Add some randomness to simulate real spread fluctuations
            np.random.seed(42) # For reproducibility
            spreads = base_spread + np.random.exponential(scale=0.01, size=len(df))
            spreads = np.maximum(0.01, spreads) # Ensure spread is at least 1 cent
            
            # Calculate synthetic Bid and Ask
            df['bid_price'] = df['Close'] - (spreads / 2)
            df['ask_price'] = df['Close'] + (spreads / 2)
            
            # Synthesize volumes (distributing the 5m candle volume)
            # This is a rough proxy: assume bid/ask sizes are a fraction of the period volume
            avg_vol_per_tick = df['Volume'] / 300.0 # roughly 300 seconds in 5 mins
            df['bid_size'] = np.maximum(100, avg_vol_per_tick * np.random.uniform(0.8, 1.2, size=len(df)))
            df['ask_size'] = np.maximum(100, avg_vol_per_tick * np.random.uniform(0.8, 1.2, size=len(df)))
            
            # Keep only what we need for the environment
            df = df[['Datetime', 'Ticker', 'bid_price', 'bid_size', 'ask_price', 'ask_size']]
            df = df.rename(columns={'Datetime': 'timestamp'})
            
            all_data.append(df)
            
        except Exception as e:
            print(f"Error processing {ticker}: {e}")

    if not all_data:
        print("Failed to download any data.")
        return

    # Combine all tickers
    final_df = pd.concat(all_data, ignore_index=True)
    
    # Sort chronologically
    final_df = final_df.sort_values(by='timestamp')
    
    # Perform 80/20 Train/Test Split based on chronological time
    split_index = int(len(final_df) * 0.80)
    train_df = final_df.iloc[:split_index]
    test_df = final_df.iloc[split_index:]
    
    # Save to CSV
    train_path = 'hdrl-portfolio-executioner/data/train_data.csv'
    test_path = 'hdrl-portfolio-executioner/data/test_data.csv'
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Success! Data saved to 'hdrl-portfolio-executioner/data/'")
    print(f"Train set: {len(train_df)} rows")
    print(f"Test set: {len(test_df)} rows")

if __name__ == "__main__":
    generate_historical_data()
