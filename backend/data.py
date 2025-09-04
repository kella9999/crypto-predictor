# backend/data.py - Data fetching and caching

import os
import time
from datetime import datetime, timedelta
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import config

def create_session_with_retries(retries=3, backoff_factor=0.5):
    """Create requests session with retry logic."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

def _fetch_binance(symbol, timeframe, since, limit):
    """Binance data fetcher."""
    session = create_session_with_retries()
    base_url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": timeframe, "limit": limit}
    if since:
        params["startTime"] = int(since.timestamp() * 1000)

    response = session.get(base_url, params=params, timeout=15)
    response.raise_for_status()

    data = response.json()
    df = pd.DataFrame(
        data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df[["open", "high", "low", "close", "volume"]] = df[
        ["open", "high", "low", "close", "volume"]
    ].astype(float)
    return df

def _fetch_bybit(symbol, timeframe, since, limit):
    """Bybit data fetcher (placeholder)."""
    return None

def _fetch_kraken(symbol, timeframe, since, limit):
    """Kraken data fetcher (placeholder)."""
    return None

def _fetch_with_multiple_exchanges(symbol, timeframe, since, limit):
    """Try multiple exchanges for redundancy."""
    exchanges = [_fetch_binance, _fetch_bybit, _fetch_kraken]

    for exchange_func in exchanges:
        try:
            df = exchange_func(symbol, timeframe, since, limit)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            print(f"Exchange {exchange_func.__name__} failed: {e}")
            continue

    return None

def get_historical_data(symbol, interval="1m", limit=500, cache_ttl_minutes=config.CACHE_TTL_MINUTES):
    """
    Fetch OHLCV data with local caching.
    Uses Binance first, falls back to others.
    """
    os.makedirs(config.DATA_DIR, exist_ok=True)
    fname = os.path.join(config.DATA_DIR, f"{symbol}_{interval}.csv")

    # If cache exists and is fresh, load it
    if os.path.exists(fname):
        mtime = datetime.fromtimestamp(os.path.getmtime(fname))
        if datetime.utcnow() - mtime < timedelta(minutes=cache_ttl_minutes):
            try:
                df = pd.read_csv(fname, parse_dates=["timestamp"])
                if not df.empty:
                    return df
            except Exception as e:
                print(f"Error loading cached data: {e}")

    # Otherwise fetch new data
    since = None
    df = _fetch_with_multiple_exchanges(symbol, interval, since, limit)

    if df is not None and not df.empty:
        df.to_csv(fname, index=False)
    else:
        print(f"Failed to fetch data for {symbol} {interval}")

    return df
