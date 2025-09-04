# features.py - Feature engineering

import pandas as pd
import numpy as np
from backend.indicators import sma, ema, rsi, vwap, macd, atr, bollinger_bands

def make_row_features(df: pd.DataFrame) -> pd.Series:
    """
    Generate feature row from the last part of a dataframe (latest candle).
    Uses the full provided window (df). Requires at least 31 rows to compute long lookbacks.
    """
    required_cols = ["open", "high", "low", "close", "volume"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"DataFrame missing required columns: {required_cols}")

    # Need at least 31 rows to compute 30-period pct_change
    if df.shape[0] < 31:
        return None

    last = df.reset_index(drop=True)
    macd_line, macd_signal, macd_hist = macd(last["close"])

    feat = {
        "ret_1": last["close"].pct_change().iloc[-1],
        "ret_5": last["close"].pct_change(5).iloc[-1],
        "ret_10": last["close"].pct_change(10).iloc[-1],
        "ret_20": last["close"].pct_change(20).iloc[-1],
        "ret_30": last["close"].pct_change(30).iloc[-1],
        "sma_3": sma(last["close"], 3).iloc[-1],
        "sma_6": sma(last["close"], 6).iloc[-1],
        "sma_12": sma(last["close"], 12).iloc[-1],
        "ema_6": ema(last["close"], 6).iloc[-1],
        "ema_12": ema(last["close"], 12).iloc[-1],
        "price_vs_sma6": last["close"].iloc[-1] / sma(last["close"], 6).iloc[-1] - 1,
        "price_vs_ema12": last["close"].iloc[-1] / ema(last["close"], 12).iloc[-1] - 1,
        "rsi_14": rsi(last["close"], 14).iloc[-1],
        "rsi_28": rsi(last["close"], 28).iloc[-1],
        "macd": macd_line.iloc[-1],
        "macd_signal": macd_signal.iloc[-1],
        "macd_hist": macd_hist.iloc[-1],
        "macd_hist_prev": macd_hist.iloc[-2],
        "atr_14": atr(last, 14).iloc[-1],
        "volatility_5": last["close"].pct_change().rolling(5).std().iloc[-1],
        "volume": last["volume"].iloc[-1],
        "volume_ratio": last["volume"].iloc[-1] / last["volume"].rolling(10).mean().iloc[-1],
        "vwap": vwap(last).iloc[-1],
        "bb_position": (
            (last["close"].iloc[-1] - bollinger_bands(last["close"])[2].iloc[-1]) /
            (bollinger_bands(last["close"])[1].iloc[-1] - bollinger_bands(last["close"])[2].iloc[-1] + 1e-9)
        ),
        "high_low_ratio": last["high"].iloc[-1] / last["low"].iloc[-1] - 1,
        "body_size": (last["close"].iloc[-1] - last["open"].iloc[-1]) / last["open"].iloc[-1],
    }
    return pd.Series(feat)

def generate_supervised(df: pd.DataFrame, n_lags: int = 30, prediction_horizon: int = 1):
    """
    Turn OHLCV data into supervised learning dataset (X, y).
    X = engineered features
    y_class = binary (next candle up/down)
    y_reg = regression (next close price)
    """
    X, y_class, y_reg = [], [], []
    for i in range(n_lags, len(df) - 1):
        window = df.iloc[i - n_lags:i + 1].copy()
        feat = make_row_features(window)
        if feat is None or feat.isnull().any():
            continue
        X.append(feat.values)
        # Classification target
        y_class.append(1 if df["close"].iloc[i + 1] > df["close"].iloc[i] else 0)
        # Regression target
        y_reg.append(df["close"].iloc[i + 1])

    if not X:
        return None, None, None, None

    feature_names = feat.index.tolist()
    X = pd.DataFrame(X, columns=feature_names)
    y_class = pd.Series(y_class)
    y_reg = pd.Series(y_reg)
    return X, y_class, y_reg, feature_names
