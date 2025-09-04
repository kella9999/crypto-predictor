# backend/indicators.py - Technical indicators

import pandas as pd
import numpy as np

def sma(series, window):
    """Simple Moving Average."""
    return series.rolling(window).mean()

def ema(series, window):
    """Exponential Moving Average."""
    return series.ewm(span=window, adjust=False).mean()

def atr(df, period=14):
    """
    Average True Range (ATR).
    Expects df with columns: high, low, close.
    Returns a pandas Series.
    """
    high = df['high']
    low = df['low']
    close = df['close']
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    return tr.rolling(period).mean()

def rsi(series, period=14):
    """Relative Strength Index."""
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=period).mean()
    ma_down = down.rolling(window=period).mean()
    rs = ma_up / ma_down
    return 100 - (100 / (1 + rs))

def vwap(df):
    """Volume Weighted Average Price."""
    tp = (df['high'] + df['low'] + df['close']) / 3
    return (tp * df['volume']).cumsum() / df['volume'].cumsum()

def macd(series, short=12, long=26, signal=9):
    """MACD, Signal Line, and Histogram."""
    exp1 = series.ewm(span=short, adjust=False).mean()
    exp2 = series.ewm(span=long, adjust=False).mean()
    macd_line = exp1 - exp2
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger_bands(series, window=20, num_std=2):
    """Bollinger Bands: Middle, Upper, Lower."""
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * num_std)
    lower_band = rolling_mean - (rolling_std * num_std)
    return rolling_mean, upper_band, lower_band
