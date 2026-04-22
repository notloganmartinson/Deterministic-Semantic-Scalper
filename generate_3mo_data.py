import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_data():
    print("Generating 3 months of high-frequency synthetic L2 data...")
    # 63 trading days (~3 months)
    start_date = datetime(2023, 1, 1, 9, 30, 0)
    
    l2_records = []
    news_records = []
    
    current_price = 150.0
    
    news_templates = [
        "Company XYZ announces better than expected earnings.",
        "CEO steps down unexpectedly.",
        "Regulatory probe initiated by SEC.",
        "Analysts upgrade price target.",
        "Supply chain issues disrupt manufacturing.",
        "New product line revealed at keynote.",
        "Federal reserve raises interest rates.",
        "Competitor files lawsuit over patent infringement.",
        "Record breaking quarterly revenue reported.",
        "Major security vulnerability patched."
    ]
    
    np.random.seed(42)
    
    for day in range(90): # 90 calendar days
        current_time = start_date + timedelta(days=day)
        # Skip weekends
        if current_time.weekday() >= 5:
            continue
            
        current_time = current_time.replace(hour=9, minute=30, second=0, microsecond=0)
        
        # 1 tick every 5 seconds for 6.5 hours = 4680 ticks per day
        # 63 trading days * 4680 = ~294,840 ticks
        for tick in range(4680):
            current_time += timedelta(seconds=5)
            
            # Random walk price action
            current_price += np.random.normal(0, 0.02)
            spread = max(0.01, np.random.normal(0.02, 0.01))
            
            bid = round(current_price - (spread / 2), 2)
            ask = round(current_price + (spread / 2), 2)
            bid_size = int(np.random.uniform(100, 1000))
            ask_size = int(np.random.uniform(100, 1000))
            
            # Format with trailing zeros for microseconds to match Polars strict parsing
            ts_str = current_time.strftime('%Y-%m-%d %H:%M:%S.%f')
            
            l2_records.append([ts_str, bid, bid_size, ask, ask_size])
            
            # Roughly 3 news events per day to keep LLM batch time under 5 minutes
            if np.random.random() < 0.0006:
                headline = np.random.choice(news_templates)
                # Offset the news by a few milliseconds so it interleaves correctly
                news_time = current_time + timedelta(milliseconds=np.random.randint(10, 500))
                news_ts_str = news_time.strftime('%Y-%m-%d %H:%M:%S.%f')
                news_records.append([news_ts_str, headline])
                
    l2_df = pd.DataFrame(l2_records, columns=["Timestamp", "Bid", "Bid_Size", "Ask", "Ask_Size"])
    news_df = pd.DataFrame(news_records, columns=["Timestamp", "Headline"])
    
    # Save to CSV
    l2_path = "/mnt/storage/morningstar_pitch/3mo_l2.csv"
    news_path = "/mnt/storage/morningstar_pitch/3mo_news.csv"
    
    l2_df.to_csv(l2_path, index=False)
    news_df.to_csv(news_path, index=False)
    
    print(f"Success! Generated {len(l2_df)} L2 ticks and {len(news_df)} News events.")
    print(f"Saved to {l2_path} and {news_path}")

if __name__ == "__main__":
    generate_data()
