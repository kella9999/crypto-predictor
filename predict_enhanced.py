#!/usr/bin/env python3
import argparse
import os
import joblib
import pandas as pd
import numpy as np
from utils import get_data_path, get_model_path, make_features

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("coin", help="Coin symbol, e.g. BTCUSDT")
    parser.add_argument("interval", help="Interval, e.g. 1m, 3m, 5m, 15m")
    parser.add_argument("--debug", action="store_true", help="Show debug info")
    args = parser.parse_args()

    coin = args.coin.upper()
    interval = args.interval

    # Paths
    data_path = get_data_path(coin, interval)
    model_path = get_model_path(coin, interval)

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    if not os.path.exists(data_path):
        print(f"❌ Data not found: {data_path}")
        return

    # Load model
    model = joblib.load(model_path)

    # Load latest data
    df = pd.read_csv(data_path)
    if len(df) < 10:
        print("❌ Not enough data to predict.")
        return

    # Generate features (same as training)
    df_feat = make_features(df.copy())

    # Take the latest row for prediction
    latest = df_feat.iloc[-1:]
    X_latest = latest.drop(columns=["target"], errors="ignore")

    # Predict
    pred_class = model.predict(X_latest)[0]
    pred_proba = model.predict_proba(X_latest)[0]

    print(f"📈 Prediction for {coin} {interval}: {'UP' if pred_class==1 else 'DOWN'} "
          f"(p(up)={pred_proba[1]:.3f}, p(down)={pred_proba[0]:.3f})")

    if args.debug:
        print("\n🔍 Features used:")
        print(X_latest.tail(1).to_string())

if __name__ == "__main__":
    main()
