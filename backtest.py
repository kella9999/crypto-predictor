import pandas as pd
import joblib
import os
import json
from datetime import datetime
import config
import storage
from features import generate_supervised
from metrics import classification_metrics, regression_metrics

def backtest(symbol, interval, start_idx=400, threshold=0.8):
    """Walk-forward backtest: load cached data, run model, compute metrics, log to DB."""
    # --- Load data ---
    path = os.path.join(config.DATA_DIR, f"{symbol}_{interval}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No cached data found: {path}")

    df = pd.read_csv(path, parse_dates=["timestamp"])
    if len(df) <= start_idx:
        raise ValueError("Not enough rows for backtest. Increase data length or lower start_idx.")

    # --- Generate supervised dataset ---
    X, y = generate_supervised(df)

    # --- Load models ---
    clf_path = os.path.join(config.MODEL_DIR, f"{symbol}_{interval}_clf.joblib")
    reg_path = os.path.join(config.MODEL_DIR, f"{symbol}_{interval}_reg.joblib")
    if not (os.path.exists(clf_path) and os.path.exists(reg_path)):
        raise FileNotFoundError(f"Models not found for {symbol} {interval}")

    clf = joblib.load(clf_path)
    reg = joblib.load(reg_path)

    # --- Walk-forward simulation ---
    y_true, y_pred, probas, yhat_price = [], [], [], []
    for i in range(start_idx, len(X)):
        Xi = X.iloc[[i]]
        yi = y.iloc[i]

        proba_up = float(clf.predict_proba(Xi)[:, 1][0])
        yhat = 1 if proba_up >= threshold else 0
        price_pred = float(reg.predict(Xi)[0])

        y_true.append(int(yi))
        y_pred.append(yhat)
        probas.append(proba_up)
        yhat_price.append(price_pred)

    # --- Metrics ---
    clf_metrics = classification_metrics(y_true, y_pred, probas, threshold)
    reg_metrics = regression_metrics(df["close"].iloc[start_idx+1:start_idx+1+len(y_true)], yhat_price)

    out = {
        "classification": clf_metrics,
        "regression": reg_metrics,
        "n": len(y_true),
        "threshold": threshold
    }

    # --- Log to SQLite ---
    ts = datetime.utcnow().isoformat()
    storage.log_metrics(symbol, interval, "backtest", json.dumps(out), ts)

    return out

