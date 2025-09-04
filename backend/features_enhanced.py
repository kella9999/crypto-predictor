# backend/features_enhanced.py
import pandas as pd
import numpy as np
import sqlite3
from typing import List

# -------------------------
# Technical indicator helpers
# -------------------------
def sma(series: pd.Series, period: int):
    return series.rolling(period).mean()

def std(series: pd.Series, period: int):
    return series.rolling(period).std()

def bollinger_bands(series: pd.Series, period: int = 20, n_std: float = 2.0):
    mavg = sma(series, period)
    s = std(series, period)
    upper = mavg + n_std * s
    lower = mavg - n_std * s
    return mavg, upper, lower

def rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = -1 * delta.clip(upper=0.0)
    ma_up = up.ewm(com=period-1, adjust=False).mean()
    ma_down = down.ewm(com=period-1, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def true_range(df: pd.DataFrame):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr

def atr(df: pd.DataFrame, period: int = 14):
    tr = true_range(df)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def vwap(df: pd.DataFrame):
    tp = (df['high'] + df['low'] + df['close']) / 3.0
    return (tp * df['volume']).cumsum() / (df['volume'].cumsum() + 1e-9)

# -------------------------
# Rolling + lag features
# -------------------------
def add_rolling_features(df: pd.DataFrame, windows: List[int] = [3,5,10,20]):
    for w in windows:
        df[f'close_mean_{w}'] = df['close'].rolling(w).mean()
        df[f'close_std_{w}'] = df['close'].rolling(w).std()
        df[f'close_min_{w}'] = df['close'].rolling(w).min()
        df[f'close_max_{w}'] = df['close'].rolling(w).max()
        df[f'volume_mean_{w}'] = df['volume'].rolling(w).mean()
    return df

def add_lag_features(df: pd.DataFrame, lags: List[int] = [1,2,3,5,10]):
    for l in lags:
        df[f'close_lag_{l}'] = df['close'].shift(l)
        df[f'volume_lag_{l}'] = df['volume'].shift(l)
    return df

def add_volume_spike(df: pd.DataFrame, window: int = 20, thresh: float = 3.0):
    df['vol_mean'] = df['volume'].rolling(window).mean()
    df['vol_std'] = df['volume'].rolling(window).std().fillna(0.0)
    df['vol_spike'] = ((df['volume'] - df['vol_mean']) > (thresh * (df['vol_std'] + 1e-9))).astype(int)
    df.drop(['vol_mean','vol_std'], axis=1, inplace=True, errors='ignore')
    return df

# -------------------------
# Orderbook imbalance PROXY (from candle internals)
# -------------------------
def imbalance_proxy_from_candle(df: pd.DataFrame):
    """
    Lightweight proxy derived from candle internals:
    ratio = (close - open) / (high - low) scaled by volume
    Also position within candle: (close - low) / (high - low)
    """
    eps = 1e-9
    df = df.copy()
    df['range'] = (df['high'] - df['low']).replace(0, eps)
    df['c_o'] = (df['close'] - df['open']) / df['range']
    df['pos'] = (df['close'] - df['low']) / df['range']
    df['vol_pressure'] = (df['c_o'] * df['volume'])
    # normalized forms
    df['imbalance_proxy'] = df['vol_pressure'] / (df['volume'].rolling(20).mean() + eps)
    return df

# -------------------------
# Multi-timeframe join helper should be provided by backend.mtf
# but we'll accept merged frames with timestamp column
# -------------------------
def join_orderbook_snapshots(df: pd.DataFrame, db_path: str = "orderbook.db", symbol: str = None, interval: str = None):
    if 'timestamp' not in df.columns:
        return df
    try:
        conn = sqlite3.connect(db_path)
        q = "SELECT ts_ms as timestamp, best_bid, best_ask, spread, sum_bid, sum_ask, imbalance FROM orderbook_snapshots"
        params = ()
        if symbol is not None and interval is not None:
            q += " WHERE symbol=? AND interval=?"
            params = (symbol, interval)
        q += " ORDER BY ts_ms"
        ob = pd.read_sql_query(q, conn, params=params)
        conn.close()
        if ob.empty:
            return df
        ob['timestamp'] = ob['timestamp'].astype('int64')
        merged = pd.merge_asof(df.sort_values('timestamp'), ob.sort_values('timestamp'), on='timestamp', direction='backward')
        return merged
    except Exception:
        return df

# -------------------------
# Regime detection hook will be used from backend.regime
# -------------------------

# -------------------------
# Main preparation function for Phase 1+2
# -------------------------
def prepare_features_phase12(df: pd.DataFrame, symbol: str, interval: str):
    """
    Input df: must contain columns ['open','high','low','close','volume'] and timestamp (ms) column named 'timestamp'
    Returns: df with engineered features ready for modeling (drops NaNs).
    """
    d = df.copy().reset_index(drop=True)
    # technical
    d['vwap'] = vwap(d)
    d = add_rolling_features(d)
    d = add_lag_features(d)
    d = add_volume_spike(d)
    # indicators
    ma, up, dn = bollinger_bands(d['close'], period=20, n_std=2.0)
    d['bb_ma'] = ma; d['bb_up'] = up; d['bb_dn'] = dn
    d['bb_width'] = (up - dn) / (d['close'] + 1e-9)
    d['bb_pos'] = (d['close'] - ma) / ( (up-dn) + 1e-9 )
    d['rsi_14'] = rsi(d['close'], 14)
    macd_line, macd_signal, macd_hist = macd(d['close'])
    d['macd'] = macd_line; d['macd_signal'] = macd_signal; d['macd_hist'] = macd_hist
    d['atr_14'] = atr(d, 14)
    # orderbook proxy
    d = imbalance_proxy_from_candle(d)
    # join actual orderbook snapshots if available
    d = join_orderbook_snapshots(d, db_path="orderbook.db", symbol=symbol, interval=interval)
    # drop rows with NaN
    d = d.dropna().reset_index(drop=True)
    return d

# row-level helper used by the app to build a single vector from tail rows
def make_row_features(df_tail: pd.DataFrame, symbol: str, interval: str):
    """
    df_tail: most recent rows (tail) with columns open, high, low, close, volume, timestamp (ms)
    returns: pandas Series (latest row features) or None
    """
    try:
        dfp = prepare_features_phase12(df_tail, symbol, interval)
        if dfp is None or dfp.empty:
            return None
        return dfp.iloc[-1]
    except Exception:
        return None

