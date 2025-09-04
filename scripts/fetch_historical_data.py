#!/usr/bin/env python3
"""
Batch historical data fetcher for multiple coins and timeframes
"""

import os
import pandas as pd
import requests
from datetime import datetime, timedelta
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import config

def fetch_klines(symbol, interval, limit=1000, retries=3):
    """Fetch OHLCV data from Binance"""
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": symbol.upper(),
        "interval": interval,
        "limit": limit
    }
    
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            if not data:
                print(f"No data returned for {symbol} {interval}")
                return None
                
            # Convert to DataFrame
            columns = [
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades", "taker_buy_base",
                "taker_buy_quote", "ignore"
            ]
            
            df = pd.DataFrame(data, columns=columns)
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            
            # Convert types
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            numeric_cols = ["open", "high", "low", "close", "volume"]
            df[numeric_cols] = df[numeric_cols].astype(float)
            
            return df
            
        except requests.exceptions.RequestException as e:
            print(f"Attempt {attempt + 1} failed for {symbol} {interval}: {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            continue
            
    return None

def save_data(df, symbol, interval):
    """Save data to CSV file"""
    if df is None or df.empty:
        return False
        
    os.makedirs(config.DATA_DIR, exist_ok=True)
    filename = f"{symbol}_{interval}.csv"
    filepath = os.path.join(config.DATA_DIR, filename)
    
    try:
        df.to_csv(filepath, index=False)
        print(f"Saved {len(df)} rows to {filename}")
        return True
    except Exception as e:
        print(f"Error saving {filename}: {e}")
        return False

def fetch_and_save(symbol, interval, limit=1000):
    """Fetch and save data for a single symbol-interval pair"""
    print(f"Fetching {symbol} {interval}...")
    
    df = fetch_klines(symbol, interval, limit)
    if df is not None:
        success = save_data(df, symbol, interval)
        if success:
            print(f"✓ Successfully processed {symbol} {interval}")
            return True
        else:
            print(f"✗ Failed to save {symbol} {interval}")
            return False
    else:
        print(f"✗ Failed to fetch {symbol} {interval}")
        return False

def main():
    """Main function to fetch data for all coins and timeframes"""
    coins = config.COINS
    timeframes = config.TIMEFRAMES
    limit = 1000  # Max candles per request
    
    print(f"Fetching data for {len(coins)} coins and {len(timeframes)} timeframes")
    print(f"Coins: {', '.join(coins)}")
    print(f"Timeframes: {', '.join(timeframes)}")
    
    # Create all combinations
    tasks = []
    for coin in coins:
        for tf in timeframes:
            tasks.append((coin, tf, limit))
    
    # Use threading for parallel downloads
    successful = 0
    total = len(tasks)
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_task = {
            executor.submit(fetch_and_save, coin, tf, limit): (coin, tf)
            for coin, tf, limit in tasks
        }
        
        for future in as_completed(future_to_task):
            coin, tf = future_to_task[future]
            try:
                if future.result():
                    successful += 1
            except Exception as e:
                print(f"Error processing {coin} {tf}: {e}")
    
    print(f"\nDownload completed: {successful}/{total} successful")
    
    if successful == total:
        print("✓ All downloads completed successfully!")
    else:
        print("⚠ Some downloads failed. Check the logs above.")

if __name__ == "__main__":
    main()
