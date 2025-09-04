# train.py - Enhanced training with consistent features

import os
import argparse
import joblib
import traceback
from datetime import datetime
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from xgboost import XGBClassifier, XGBRegressor

import config
from backend import data as data_module
from features import generate_supervised

MODEL_DIR = config.MODEL_DIR
os.makedirs(MODEL_DIR, exist_ok=True)

def train_pair(coin, timeframe):
    print(f"[{datetime.utcnow().isoformat()}] Training {coin} {timeframe}")
    try:
        df = data_module.get_historical_data(coin, timeframe, limit=5000)
        if df is None or df.empty:
            print("No data returned, skipping.")
            return
        X, y_cls, y_reg, feature_names = generate_supervised(df)
        if X is None or X.empty:
            print("Insufficient features after processing.")
            return

        # Use TimeSeriesSplit for robust validation
        tscv = TimeSeriesSplit(n_splits=5)

        # Classifier with GridSearchCV
        clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        param_grid_clf = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
        }
        grid_search_clf = GridSearchCV(clf, param_grid_clf, cv=tscv, n_jobs=-1, verbose=1)
        grid_search_clf.fit(X, y_cls)
        best_clf = grid_search_clf.best_estimator_
        acc = best_clf.score(X.iloc[-len(y_cls)//5:], y_cls.iloc[-len(y_cls)//5:])
        clf_path = os.path.join(MODEL_DIR, f"{coin}_{timeframe}_clf.joblib")
        joblib.dump(best_clf, clf_path)
        print(f"Saved classifier -> {clf_path} (best params={grid_search_clf.best_params_}, acc={acc:.4f})")

        # Regressor with GridSearchCV
        reg = XGBRegressor()
        param_grid_reg = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
        }
        grid_search_reg = GridSearchCV(reg, param_grid_reg, cv=tscv, n_jobs=-1, verbose=1)
        grid_search_reg.fit(X, y_reg)
        best_reg = grid_search_reg.best_estimator_
        reg_path = os.path.join(MODEL_DIR, f"{coin}_{timeframe}_reg.joblib")
        joblib.dump(best_reg, reg_path)
        print(f"Saved regressor -> {reg_path} (best params={grid_search_reg.best_params_})")

    except Exception as e:
        print("Error during training:", str(e))
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", type=str, help="Symbol like BTCUSDT")
    parser.add_argument("--timeframe", type=str, help="1m/3m/5m/15m")
    args = parser.parse_args()

    coins = [args.coin] if args.coin else config.COINS
    tfs = [args.timeframe] if args.timeframe else config.TIMEFRAMES

    for coin in coins:
        for tf in tfs:
            train_pair(coin, tf)

if __name__ == "__main__":
    main()
