python3 - <<'PY'
import requests, pandas as pd, time, sys, os
def fetch_and_save(symbol, interval, limit=1000):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol":symbol, "interval":interval, "limit":limit}
    r = requests.get(url, params=params, timeout=20)
    data = r.json()
    cols = ["open_time","open","high","low","close","volume","close_time","q","n","taker_base","taker_quote","ignore"]
    df = pd.DataFrame(data, columns=cols)
    df = df.rename(columns={"open_time":"timestamp"})
    df = df[['timestamp','open','high','low','close','volume']]
    df['timestamp'] = df['timestamp'].astype(int)
    df[['open','high','low','close','volume']] = df[['open','high','low','close','volume']].astype(float)
    out = f"backend/data/{symbol}_{interval}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("Wrote", out, "rows", len(df))
# Example:
fetch_and_save("BTCUSDT","3m",1000)
fetch_and_save("BTCUSDT","5m",1000)
fetch_and_save("BTCUSDT","15m",1000)
PY
