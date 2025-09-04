#!/usr/bin/env python3
"""
Continuous data updater - runs in background to keep data fresh
"""

import time
import pandas as pd
import requests
from datetime import datetime
import os
import config
from backend.data import get_historical_data

def update_single_pair(symbol, interval):
    """Update data for a single symbol-interval pair"""
    try:
        # Get existing data
        filepath = os.path.join(config.DATA_DIR, f"{symbol}_{interval}.csv")
        
        if os.path.exists(filepath):
            existing_df = pd.read_csv(filepath)
            last_timestamp = existing_df["timestamp"].max()
            last_time = pd.to_datetime(last_timestamp, unit="ms")
        else:
            last_time = None
        
        # Fetch new data
        new_data = get_historical_data(symbol, interval, limit=100)
        
        if new_data is not None and not new_data.empty:
            if last_time is not None:
                # Filter only new data
                new_data = new_data[new_data["timestamp"] > last_timestamp]
            
            if not new_data.empty:
                # Append to existing file
                if os.path.exists(filepath):
                    combined_df = pd.concat([existing_df, new_data], ignore_index=True)
                    # Remove duplicates
                    combined_df = combined_df.drop_duplicates(subset=["timestamp"])
                    combined_df.to_csv(filepath, index=False)
                    print(f"Updated {symbol} {interval}: +{len(new_data)} candles")
                else:
                    new_data.to_csv(filepath, index=False)
                    print(f"Created {symbol} {interval}: {len(new_data)} candles")
                
                return len(new_data)
        
        return 0
        
    except Exception as e:
        print(f"Error updating {symbol} {interval}: {e}")
        return 0

def main():
    """Main update loop"""
    update_interval = 300  # 5 minutes in seconds
    
    print(f"Starting data updater. Checking every {update_interval//60} minutes...")
    print("Press Ctrl+C to stop")
    
    try:
        while True:
            total_updates = 0
            
            for symbol in config.COINS:
                for interval in config.TIMEFRAMES:
                    updates = update_single_pair(symbol, interval)
                    total_updates += updates
                    time.sleep(1)  # Brief delay between requests
            
            if total_updates > 0:
                print(f"Updated {total_updates} total candles at {datetime.now()}")
            else:
                print(f"No updates at {datetime.now()}")
            
            time.sleep(update_interval)
            
    except KeyboardInterrupt:
        print("\nUpdate service stopped by user")

if __name__ == "__main__":
    main()
