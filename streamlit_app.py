# streamlit_app.py

import os
import time
import glob
import json
import joblib
import pathlib
import traceback
import subprocess
import pandas as pd
import numpy as np
from datetime import datetime
import streamlit as st

import plotly.graph_objects as go

# ---- Backend imports and compatibility
# Place all required local imports below; comment out if not present
try:
    from backend.predictions_db import init_db, save_prediction, get_latest, get_pending, mark_done
except ImportError:
    # Fallback for environments where backend is missing
    def init_db(): pass
    def save_prediction(*a, **kw): pass
    def get_latest(*a, **kw): return []
    def get_pending(*a, **kw): return []
    def mark_done(*a, **kw): pass

try:
    from backend.features_enhanced import make_row_features
except ImportError:
    def make_row_features(*a, **kw): return None
try:
    from backend.mtf import resample_ohlcv, join_mtf
except ImportError:
    pass
try:
    from backend.utils import get_data_path, get_model_path
except ImportError:
    def get_data_path(symbol, interval):
        return os.path.join("backend", "data", f"{symbol}_{interval}.csv")
    def get_model_path(symbol, interval, typ='clf'):
        fn = f"{symbol}_{interval}_{typ}.joblib"
        return os.path.join("backend", "model", fn)

# ---- Init
init_db()
st.set_page_config(page_title="Crypto Predictors MultiApp", layout="wide")

# ---- Sidebar controls (merged)
st.sidebar.title("Controls")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT"]
INTERVALS = ["1m", "3m", "5m", "15m"]
symbol = st.sidebar.selectbox("Symbol", SYMBOLS, index=0)
interval = st.sidebar.selectbox("Interval", INTERVALS, index=1)
rows_to_use = st.sidebar.slider("Rows to use (tail)", 10, 2000, 50, 10)
refresh_models = st.sidebar.button("Refresh model list")
model_version = st.sidebar.text_input("Model version tag", value="multitask_v1")
st.sidebar.markdown("---")
st.sidebar.caption("Put CSVs in backend/data/, models in backend/model/")

# ---- Helpers (merged)
MODEL_ROOT = os.path.join("backend", "model")
DATA_ROOT = os.path.join("backend", "data")

def list_model_files():
    out = []
    for root, dirs, files in os.walk(MODEL_ROOT):
        for f in files:
            out.append(os.path.join(root, f))
    return sorted(out, key=os.path.getmtime, reverse=True)

def guess_model_locations(sym, iv):
    candidates = []
    candidates.append(os.path.join(MODEL_ROOT, f"{sym}_{iv}"))
    for ext in (".joblib", ".pkl"):
        candidates.append(os.path.join(MODEL_ROOT, f"{sym}_{iv}_clf{ext}"))
        candidates.append(os.path.join(MODEL_ROOT, f"{sym}_{iv}_reg{ext}"))
    globb = glob.glob(os.path.join(MODEL_ROOT, f"{sym}_{iv}*"))
    candidates.extend(globb)
    return [c for c in candidates if os.path.exists(c)]

def build_latest_feature_vector(sym, iv, rows=50):
    csv = get_data_path(sym, iv)
    if not os.path.exists(csv):
        raise FileNotFoundError(f"CSV not found: {csv}")
    df = pd.read_csv(csv)
    if df.empty:
        raise RuntimeError("CSV is empty")
    required_cols = ["open", "high", "low", "close", "volume"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV missing required columns: {required_cols}")
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df_tail = df.tail(rows)
    feat_series = make_row_features(df_tail, sym, iv) if 'make_row_features' in globals() else None
    if feat_series is None:
        raise ValueError("Failed to generate features from data.")
    return pd.DataFrame([feat_series])

def safe_scale(X, scaler):
    return X

def load_model_components(sym, iv):
    clf = reg = scaler = None
    src = "Unknown"
    clf_path = get_model_path(sym, iv, typ='clf')
    reg_path = get_model_path(sym, iv, typ='reg')
    if os.path.exists(clf_path):
        clf = joblib.load(clf_path)
        src = clf_path
    if os.path.exists(reg_path):
        reg = joblib.load(reg_path)
        src = reg_path if src == "Unknown" else src
    if clf is None and reg is None:
        candidates = guess_model_locations(sym, iv)
        for c in candidates:
            try:
                if 'clf' in c.lower():
                    clf = joblib.load(c)
                    src = c
                elif 'reg' in c.lower():
                    reg = joblib.load(c)
                    src = c
            except Exception:
                continue
    return clf, reg, scaler, src

# ---- Tabs
tab_names = [
    "Main",         # from old
    "Audit",        # from old
    "Orderbook",    # from old
    "Train & Evaluate", # from new
    "Model Registry",   # from new
    "Live Monitor"      # from new
]
tabs = st.tabs(tab_names)

# ---- Main Tab (from old)
with tabs[0]:
    st.header("Live Prediction (MultiTask: 3m/5m/15m)")
    st.caption("Multi-task model, logs predictions into predictions.db for auditing")
    csv_path = os.path.join("backend","data", f"{symbol}_{interval}.csv")
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path).tail(500).reset_index(drop=True)
            if 'timestamp' in df.columns:
                df['ts'] = pd.to_datetime(df['timestamp'], unit='ms')
            else:
                df['ts'] = pd.to_datetime(df.index, unit='s', errors='ignore')
            fig = go.Figure(data=[go.Candlestick(
                x=df['ts'], open=df['open'], high=df['high'], low=df['low'], close=df['close'])])
            fig.update_layout(height=350, margin=dict(l=10,r=10,t=30,b=10))
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.write("Chart error:", e)
    else:
        st.info(f"CSV for {symbol} {interval} not found at {csv_path}")

    col1, col2 = st.columns([2,1])
    with col1:
        if st.button("Run MultiTask Predict (and Log)", key="run_predict"):
            try:
                clf_path = os.path.join("backend","model", f"multitask_{symbol}_clf.joblib")
                reg_path = os.path.join("backend","model", f"multitask_{symbol}_reg.joblib")
                if not os.path.exists(clf_path) or not os.path.exists(reg_path):
                    st.error("Model files not found. Run training first (train_multitask.py).")
                else:
                    clf = joblib.load(clf_path)
                    reg = joblib.load(reg_path)
                    df_all = pd.read_csv(csv_path).tail(rows_to_use).reset_index(drop=True)
                    feat_row = make_row_features(df_all, symbol, interval) if 'make_row_features' in globals() else None
                    if feat_row is None:
                        st.error("Failed to build features from CSV.")
                    else:
                        X = feat_row.select_dtypes(include=[np.number]).to_frame().T.fillna(0)
                        cls_pred = clf.predict(X)
                        reg_pred = reg.predict(X)
                        dirs = cls_pred[0].tolist()
                        deltas = reg_pred[0].tolist()
                        now_ms = int(time.time()*1000)
                        horizon_map = {'3m':3, '5m':5, '15m':15}
                        for idx, h in enumerate(['3m','5m','15m']):
                            predicted_price = float(feat_row['close'] + deltas[idx]) if 'close' in feat_row.index else float(deltas[idx])
                            dir_str = 'up' if int(dirs[idx])==1 else 'down'
                            target_close_ts = now_ms + horizon_map[h]*60*1000
                            save_prediction(symbol, h, int(target_close_ts), predicted_price, dir_str, model_version)
                        st.success("Predictions logged for 3m,5m,15m horizons.")
                        st.write("Predicted directions (3m,5m,15m):", dirs)
                        st.write("Predicted deltas:", deltas)
            except Exception as e:
                st.error("Prediction failed: " + str(e))
                st.exception(traceback.format_exc())
    with col2:
        st.header("Model Status")
        clf_path = os.path.join("backend","model", f"multitask_{symbol}_clf.joblib")
        reg_path = os.path.join("backend","model", f"multitask_{symbol}_reg.joblib")
        if os.path.exists(clf_path):
            st.write("Classifier:", clf_path, "mtime:", time.ctime(os.path.getmtime(clf_path)))
        else:
            st.warning("Classifier model missing.")
        if os.path.exists(reg_path):
            st.write("Regressor:", reg_path, "mtime:", time.ctime(os.path.getmtime(reg_path)))
        else:
            st.warning("Regressor model missing.")

# ---- Audit Tab (from old)
with tabs[1]:
    st.header("Audit — Real vs Predicted (latest 50)")
    if st.button("Refresh audit (check pending rows)", key="refresh_audit"):
        pending = get_pending()
        updated = 0
        for r in pending:
            _id, coin, tf, created_at, target_close_ts, predicted, predicted_dir = r
            csvp = os.path.join("backend","data", f"{coin}_{tf}.csv")
            if not os.path.exists(csvp): continue
            df = pd.read_csv(csvp)
            idxs = df.index[df['timestamp'] >= target_close_ts].tolist() if 'timestamp' in df.columns else []
            if not idxs: continue
            idx0 = idxs[0]
            real_close = float(df.loc[idx0, 'close'])
            pf = 'pass' if (predicted_dir == 'up' and real_close > predicted) or (predicted_dir == 'down' and real_close < predicted) else 'fail'
            fee = 0.0007
            if predicted_dir == 'up':
                pnl = (real_close - predicted) / predicted - fee
            else:
                pnl = (predicted - real_close) / predicted - fee
            mark_done(_id, real_close, pf, pnl)
            updated += 1
        st.success(f"Updated {updated} pending rows.")
    # Show latest predictions
    df = pd.DataFrame(get_latest(100))
    if df.empty:
        st.info("No predictions recorded yet.")
    else:
        st.dataframe(df)
        done = df[df['status'] == 'done']
        if not done.empty:
            acc = (done['pass_fail'] == 'pass').mean()
            pnl_series = done['pnl'].astype(float).fillna(0.0)
            avg = pnl_series.mean()
            sr = (pnl_series.mean() / (pnl_series.std() + 1e-9)) * np.sqrt(252*24*4)
            st.metric("Accuracy (done)", f"{acc*100:.2f}%")
            st.metric("Avg PnL per trade", f"{avg:.6f}")
            st.metric("Approx Sharpe", f"{sr:.2f}")
        else:
            st.info("No completed predictions yet.")

# ---- Orderbook Tab (from old)
with tabs[2]:
    st.header("Orderbook snapshots (from orderbook.db)")
    if st.button("Show latest snapshots", key="show_orderbook"):
        dbp = "orderbook.db"
        if os.path.exists(dbp):
            try:
                import sqlite3
                conn = sqlite3.connect(dbp)
                dfob = pd.read_sql_query("SELECT * FROM orderbook_snapshots ORDER BY ts_ms DESC LIMIT 200", conn)
                conn.close()
                st.dataframe(dfob)
            except Exception as e:
                st.error(str(e))
        else:
            st.info("orderbook.db not present. Run: python3 backend/orderbook_ws.py BTCUSDT 3m")

# ---- Train & Evaluate Tab (from new)
with tabs[3]:
    st.header("🛠 Train & Evaluate")
    st.write("Train models for selected symbol & interval, runs server-side training script.")
    st.markdown("**Warning:** Training may be long. Use cron or train_all.sh for bulk training.")
    start_train = st.button("Train Now (background)", key="train_now")
    if start_train:
        log_file = f"/tmp/train_{symbol}_{interval}.log"
        cmd = f"nohup python3 train.py --coin {symbol} --timeframe {interval} > {log_file} 2>&1 &"
        try:
            os.system(cmd)
            st.success(f"Started training for {symbol} {interval} (logs: `{log_file}`)")
            st.info("Refresh the Model Registry after training completes.")
        except Exception as e:
            st.error("Failed to start training: " + str(e))
    st.markdown("Manual training helper:")
    st.text("You can also run training from shell:\n`python3 train.py --coin SYMBOL --timeframe INTERVAL`")

# ---- Model Registry Tab (from new)
with tabs[4]:
    st.header("📚 Model Registry")
    st.write("List of saved model files under `backend/model`")
    if st.button("Refresh registry", key="refresh_registry") or refresh_models:
        st.experimental_rerun()
    files = list_model_files()
    if not files:
        st.info("No model files found under backend/model/")
    else:
        rows = []
        for f in files:
            try:
                mtime = datetime.utcfromtimestamp(os.path.getmtime(f)).isoformat()
                size = os.path.getsize(f)
                rows.append({"path": f, "mtime": mtime, "size_bytes": size})
            except Exception:
                continue
        dfm = pd.DataFrame(rows)
        st.dataframe(dfm)

# ---- Live Monitor Tab (from new)
with tabs[5]:
    st.header("🔮 Live Monitor (single-step)")
    st.write("Runs a single-step live prediction from latest cached CSV. Press to update.")
    if st.button("Run Live Prediction", key="run_live_mon"):
        try:
            X_last = build_latest_feature_vector(symbol, interval, rows=rows_to_use)
            clf, reg, scaler, src = load_model_components(symbol, interval)
            if clf is None and reg is None:
                st.warning("No model found. Train first.")
            else:
                X_scaled = safe_scale(X_last, scaler)
                direction = None; proba = None; pred_val = None
                if clf is not None:
                    if hasattr(clf, "predict_proba"):
                        proba = clf.predict_proba(X_scaled)[:,1][0]
                        direction = 1 if proba >= 0.5 else 0
                    else:
                        direction = int(clf.predict(X_scaled)[0])
                if reg is not None:
                    pred_val = float(reg.predict(X_scaled)[0])
                st.write("Model:", src)
                if direction is not None:
                    st.success(f"Direction: {'UP' if direction==1 else 'DOWN/FLAT'} (prob: {proba:.2%} )" if proba is not None else f"Direction: {'UP' if direction==1 else 'DOWN/FLAT'}")
                if pred_val is not None:
                    st.info(f"Predicted (next) value: {pred_val}")
        except Exception as e:
            st.error("Live prediction failed: " + str(e))
            st.exception(traceback.format_exc())

# ---- Footer
st.sidebar.markdown("---")
st.sidebar.text("Tip: keep CSVs in `backend/data/` and trained models in `backend/model/`.")


