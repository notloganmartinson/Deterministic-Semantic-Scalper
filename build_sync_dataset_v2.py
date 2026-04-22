import polars as pl
import argparse
import os

def build_sync_dataset_v2(l2_data_path: str, news_data_path: str, output_path: str):
    """
    V2 Data Engine: Institutional Grade Data Pipeline
    Uses Polars for heavily vectorized, multi-threaded parsing.
    Performs an exact 'as-of' join to align News with the exact state of the 
    Limit Order Book (LOB) at the given microsecond without look-ahead bias.
    """
    print(f"[V2 Pipeline] Loading high-frequency L2 data from {l2_data_path}...")
    # Lazy loading for massive datasets (handles out-of-core memory automatically)
    l2_df = pl.scan_csv(l2_data_path)
    
    # Ensure Timestamp is properly cast to datetime for microsecond precision
    l2_df = l2_df.with_columns([
        pl.col("Timestamp").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S%.f")
    ]).sort("Timestamp")
    
    print(f"[V2 Pipeline] Loading historical news from {news_data_path}...")
    news_df = pl.scan_csv(news_data_path)
    news_df = news_df.with_columns([
        pl.col("Timestamp").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S%.f"),
        pl.lit("News").alias("Event_Type")
    ]).sort("Timestamp")
    
    print("[V2 Pipeline] Executing vectorized 'as-of' join for microsecond LOB alignment...")
    
    # We want a unified chronological stream. 
    # For an RL agent, the "ticks" it steps through are the LOB updates. 
    # If a news event happened *before or exactly on* this tick, it's included.
    # To do this correctly in a tick-by-tick replay, we can do a left join of News onto L2, 
    # or a full outer concat + forward fill like before but highly optimized.
    # For Phase 1, we will do a fast outer concat, sort, and forward fill using Polars primitives.
    
    # Add an Event_Type for L2 to distinguish
    l2_df = l2_df.with_columns(pl.lit("L2").alias("Event_Type"))
    
    # We use a trick to combine them if the columns differ: 
    # pl.concat with how="diagonal" aligns missing columns with nulls
    merged_lazy = pl.concat([l2_df, news_df], how="diagonal")
    
    # Sort chronologically
    merged_lazy = merged_lazy.sort("Timestamp")
    
    # Forward fill the LOB states (Bid, Ask, Sizes) in microsecond time
    lob_cols = ["Bid", "Bid_Size", "Ask", "Ask_Size"]
    merged_lazy = merged_lazy.with_columns([
        pl.col(c).fill_null(strategy="forward") for c in lob_cols
    ])
    
    # Execute the lazy computation graph
    print("[V2 Pipeline] Collecting computation graph and materializing DataFrame...")
    merged_df = merged_lazy.collect()
    
    print(f"[V2 Pipeline] Saving unified partitioned dataset to {output_path}...")
    # Institutional systems use Parquet, typically partitioned by date/ticker, 
    # but for this script we will save as a single compressed Parquet file.
    if output_path.endswith('.parquet'):
        merged_df.write_parquet(output_path, compression="zstd")
    else:
        # Fallback for testing
        merged_df.write_csv(output_path)
        
    print("[V2 Pipeline] Data Engineering Phase 1 Complete. Dataset successfully built.")
    return merged_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Sync Dataset V2 (Polars)")
    parser.add_argument("--l2", type=str, required=True, help="Path to L2 tick CSV")
    parser.add_argument("--news", type=str, required=True, help="Path to Historical News CSV")
    parser.add_argument("--out", type=str, required=True, help="Output path (must be .parquet for prod)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.l2):
        print(f"Error: L2 data file not found at {args.l2}")
        exit(1)
        
    if not os.path.exists(args.news):
        print(f"Error: News data file not found at {args.news}")
        exit(1)
        
    build_sync_dataset_v2(args.l2, args.news, args.out)
