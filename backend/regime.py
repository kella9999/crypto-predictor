# backend/regime.py
import pandas as pd
import numpy as np

def compute_atr(df, period=14):
    hl = df['high'] - df['low']
    hc = (df['high'] - df['close'].shift()).abs()
    lc = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    return atr

def compute_regime(df, atr_period=14, vol_period=20, atr_thresh_mult=0.5, vol_thresh_mult=1.2):
    atr = compute_atr(df, atr_period)
    ret = df['close'].pct_change().fillna(0)
    vol = ret.rolling(vol_period).std().fillna(0)
    atr_th = atr.rolling(vol_period).mean().fillna(0) * atr_thresh_mult
    vol_th = vol.rolling(vol_period).mean().fillna(0) * vol_thresh_mult
    regime = pd.Series(index=df.index, dtype=object)
    regime[:] = 'range'
    regime[(atr > atr_th) & (ret.abs() > vol_th)] = 'highvol'
    regime[(atr > atr_th) & (ret.abs() <= vol_th)] = 'trend'
    return regime.fillna('range')

def encode_regime(regime_series: pd.Series):
    mapping = {'range':0, 'trend':1, 'highvol':2}
    return regime_series.map(mapping).fillna(0).astype(int)

