"""
Multi-task trainer:
- Trains classification targets: next 3m, 5m, 15m direction
- Trains regression targets: next 3m, 5m, 15m delta

Usage:
    python3 train_multitask.py BTCUSDT --rows 2000 --use_phase12
"""

import os
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

from backend.features_enhanced import prepare_features_phase12
from backend.mtf import join_mtf
from backend.regime import compute_regime, encode_regime

MODEL_ROOT = os.path.join("backend", "model")
os.makedirs(MODEL_ROOT, exist_ok=True)


def select_model():
    """Return classifier and regressor (XGB if available, else RF)."""
    if XGB_AVAILABLE:
        clf = XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=1,
            random_state=42,
        )
        reg = XGBRegressor(n_jobs=1, random_state=42)
    else:
        clf = RandomForestClassifier(n_jobs=1, random_state=42)
        reg = RandomForestRegressor(n_jobs=1, random_state=42)
    return clf, reg


def train(coin: str, rows: int = 2000, use_phase12: bool = False):
    """
    Train multitask classifier + regressor for coin.
    """
    print("Training multi-task for", coin)

    # required CSVs
    paths = {
        t: os.path.join("backend", "data", f"{coin}_{t}.csv")
        for t in ["3m", "5m", "15m"]
    }
    for t, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required CSV {p} not found. Provide coin_{t}.csv in backend/data/"
            )

    # load CSVs
    df3, df5, df15 = [pd.read_csv(paths[t]) for t in ["3m", "5m", "15m"]]

    # ensure timestamp column exists and is int64 (epoch ms)
    for df in (df3, df5, df15):
        if "timestamp" not in df.columns:
            raise ValueError("CSV must include 'timestamp' column")
        if np.issubdtype(df["timestamp"].dtype, np.number):
            df["timestamp"] = df["timestamp"].astype(np.int64)
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"]).astype(np.int64) // 10**6

    # keep only recent rows
    df3 = df3.tail(rows).reset_index(drop=True)
    df5 = df5.tail(rows * 2).reset_index(drop=True)
    df15 = df15.tail(max(int(rows / 3) + 10, 50)).reset_index(drop=True)

    # feature engineering
    f3 = prepare_features_phase12(df3, coin, "3m")
    f5 = prepare_features_phase12(df5, coin, "5m")
    f15 = prepare_features_phase12(df15, coin, "15m")

    # join multi-timeframe features into base 3m
    f3_joined = join_mtf(f3.reset_index(drop=True), df_3m=f3, df_5m=f5, df_15m=f15)

    # target construction
    tgt_df = f3[["timestamp", "close"]].copy()
    tgt_df["tgt_3m"] = tgt_df["timestamp"] + 3 * 60 * 1000
    tgt_df["tgt_5m"] = tgt_df["timestamp"] + 5 * 60 * 1000
    tgt_df["tgt_15m"] = tgt_df["timestamp"] + 15 * 60 * 1000

    def lookup_close(df_source, tgt_series):
        ts = df_source["timestamp"].values.astype(np.int64)
        close = df_source["close"].values
        import bisect

        res = []
        for t in tgt_series.values.astype(np.int64):
            idx = bisect.bisect_left(ts, t)
            res.append(float(close[idx]) if idx < len(ts) else np.nan)
        return np.array(res)

    y3 = lookup_close(df3, tgt_df["tgt_3m"])
    y5 = lookup_close(df5, tgt_df["tgt_5m"])
    y15 = lookup_close(df15, tgt_df["tgt_15m"])

    mask = (~np.isnan(y3)) & (~np.isnan(y5)) & (~np.isnan(y15))
    X = f3_joined[mask].select_dtypes(include=[np.number]).fillna(0)

    y_cls = pd.DataFrame(
        {
            "dir_3m": (y3[mask] > f3["close"].values[mask]).astype(int),
            "dir_5m": (y5[mask] > f3["close"].values[mask]).astype(int),
            "dir_15m": (y15[mask] > f3["close"].values[mask]).astype(int),
        }
    )
    y_reg = pd.DataFrame(
        {
            "delta_3m": (y3[mask] - f3["close"].values[mask]),
            "delta_5m": (y5[mask] - f3["close"].values[mask]),
            "delta_15m": (y15[mask] - f3["close"].values[mask]),
        }
    )

    print("Feature shape:", X.shape, "Targets cls:", y_cls.shape, "reg:", y_reg.shape)

    clf_base, reg_base = select_model()
    moc = MultiOutputClassifier(clf_base)
    mor = MultiOutputRegressor(reg_base)

    print("Fitting classifier...")
    moc.fit(X, y_cls)
    print("Fitting regressor...")
    mor.fit(X, y_reg)

    # quick 80/20 evaluation
    split_idx = int(X.shape[0] * 0.8)
    X_te, y_te_cls, y_te_reg = X[split_idx:], y_cls[split_idx:], y_reg[split_idx:]
    ypred_cls = pd.DataFrame(moc.predict(X_te), columns=y_te_cls.columns)
    ypred_reg = pd.DataFrame(mor.predict(X_te), columns=y_te_reg.columns)

    accs = {c: accuracy_score(y_te_cls[c], ypred_cls[c]) for c in y_te_cls.columns}
    mses = {c: mean_squared_error(y_te_reg[c], ypred_reg[c]) for c in y_te_reg.columns}

    print("Eval accuracies:", accs)
    print("Eval MSEs:", mses)

    # save models
    clf_path = os.path.join(MODEL_ROOT, f"multitask_{coin}_clf.joblib")
    reg_path = os.path.join(MODEL_ROOT, f"multitask_{coin}_reg.joblib")
    joblib.dump(moc, clf_path)
    joblib.dump(mor, reg_path)
    print("Saved:", clf_path, reg_path)

    return {"clf": clf_path, "reg": reg_path, "acc": accs, "mse": mses}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("coin", help="Symbol e.g. BTCUSDT")
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--use_phase12", action="store_true")
    args = ap.parse_args()
    train(args.coin, rows=args.rows, use_phase12=args.use_phase12)

