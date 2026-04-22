import pandas as pd
import argparse
import os

def build_sync_dataset(l2_data_path: str, news_data_path: str, output_path: str):
    """
    Loads L2 tick dataset and Historical News dataset.
    Merges them into a single, chronologically sorted DataFrame.
    Forward-fills the L2 state.
    """
    print(f"Loading L2 tick data from {l2_data_path}...")
    # Expected columns: Bid, Bid_Size, Ask, Ask_Size, Timestamp
    l2_df = pd.read_csv(l2_data_path)
    l2_df['Timestamp'] = pd.to_datetime(l2_df['Timestamp'])
    l2_df['Event_Type'] = 'L2'
    
    print(f"Loading Historical News data from {news_data_path}...")
    # Expected columns: Headline, Timestamp
    news_df = pd.read_csv(news_data_path)
    news_df['Timestamp'] = pd.to_datetime(news_df['Timestamp'])
    news_df['Event_Type'] = 'News'
    
    print("Merging and sorting chronologically...")
    # Combine the datasets
    merged_df = pd.concat([l2_df, news_df], ignore_index=True)
    
    # Sort by Timestamp to ensure perfect chronological replay
    merged_df = merged_df.sort_values(by='Timestamp')
    merged_df = merged_df.reset_index(drop=True)
    
    print("Forward-filling L2 state (Bid, Bid_Size, Ask, Ask_Size)...")
    l2_cols = ['Bid', 'Bid_Size', 'Ask', 'Ask_Size']
    # The L2 state is forward-filled so that when a 'News' event fires,
    # the exact state of the order book at that millisecond is known.
    merged_df[l2_cols] = merged_df[l2_cols].ffill()
    
    print(f"Saving unified dataset to {output_path}...")
    # Supports saving to multiple formats based on the file extension
    if output_path.endswith('.h5') or output_path.endswith('.hdf5'):
        # Requires 'tables' package installed
        merged_df.to_hdf(output_path, key='sync_dataset', mode='w', format='table')
    elif output_path.endswith('.parquet'):
        # Requires 'pyarrow' or 'fastparquet' package
        merged_df.to_parquet(output_path, index=False)
    else:
        merged_df.to_csv(output_path, index=False)
        
    print("Dataset successfully built.")
    return merged_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Sync Dataset")
    parser.add_argument("--l2", type=str, required=True, help="Path to L2 tick CSV")
    parser.add_argument("--news", type=str, required=True, help="Path to Historical News CSV")
    parser.add_argument("--out", type=str, required=True, help="Output path (e.g., output.h5, output.parquet, output.csv)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.l2):
        print(f"Error: L2 data file not found at {args.l2}")
        exit(1)
        
    if not os.path.exists(args.news):
        print(f"Error: News data file not found at {args.news}")
        exit(1)
        
    build_sync_dataset(args.l2, args.news, args.out)
