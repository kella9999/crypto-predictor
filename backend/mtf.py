# backend/mtf.py
import pandas as pd

def resample_ohlcv(df: pd.DataFrame, rule: str):
    """
    df: must have timestamp column in ms named 'timestamp' or datetime index
    rule: pandas offset alias, e.g., '3T' (3 minutes), '5T', '15T'
    returns resampled DF with timestamp column in ms.
    """
    d = df.copy()
    if 'timestamp' in d.columns:
        d['ts'] = pd.to_datetime(d['timestamp'], unit='ms')
        d = d.set_index('ts')
    elif isinstance(d.index, pd.DatetimeIndex):
        d = d
    else:
        raise ValueError("DataFrame must have 'timestamp' column (ms) or datetime index.")
    o = d['open'].resample(rule).first()
    h = d['high'].resample(rule).max()
    l = d['low'].resample(rule).min()
    c = d['close'].resample(rule).last()
    v = d['volume'].resample(rule).sum()
    out = pd.DataFrame({'open':o,'high':h,'low':l,'close':c,'volume':v}).dropna()
    out['timestamp'] = (out.index.view('int64')//10**6).astype('int64')
    return out.reset_index(drop=True)

def join_mtf(base_df, df_3m=None, df_5m=None, df_15m=None):
    """
    Merge higher timeframe features into base_df using merge_asof on 'timestamp'.
    base_df must have 'timestamp' column in ms.
    """
    out = base_df.copy().sort_values('timestamp')
    for d, tag in [(df_3m, 'tf3m'), (df_5m, 'tf5m'), (df_15m, 'tf15m')]:
        if d is None:
            continue
        d2 = d.copy().sort_values('timestamp')
        # prefix columns to avoid collision
        pref = {c: f"{tag}_{c}" for c in d2.columns if c not in ['timestamp']}
        d2 = d2.rename(columns=pref)
        out = pd.merge_asof(out, d2, on='timestamp', direction='backward')
    return out

