# backend/predictions_db.py
import sqlite3
import time
from typing import Optional, List, Dict

DB_PATH = "backend/predictions.db"

def init_db(db_path: Optional[str]=None):
    """Initialize database with preds + orderbook_snapshots tables."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    cur = conn.cursor()

    # Predictions audit table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS preds (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      coin TEXT,
      timeframe TEXT,
      created_at INTEGER,
      target_close_ts INTEGER,
      predicted REAL,
      predicted_dir TEXT,
      model_version TEXT,
      real REAL,
      pass_fail TEXT,
      pnl REAL,
      status TEXT
    )
    """)

    # Lightweight orderbook imbalance snapshots
    cur.execute("""
    CREATE TABLE IF NOT EXISTS orderbook_snapshots (
        ts_ms INTEGER PRIMARY KEY,
        bid_volume REAL,
        ask_volume REAL,
        imbalance REAL
    )
    """)

    conn.commit()
    conn.close()
    return path


def save_prediction(
    coin: str,
    timeframe: str,
    target_close_ts: int,
    predicted: float,
    predicted_dir: str,
    model_version: str="v1",
    db_path: Optional[str]=None
):
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO preds (coin, timeframe, created_at, target_close_ts, predicted, predicted_dir, model_version, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (coin, timeframe, int(time.time()), target_close_ts, float(predicted), predicted_dir, model_version, 'waiting')
    )
    conn.commit()
    conn.close()


def get_latest(n: int = 18, db_path: Optional[str]=None):
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("SELECT id, coin, timeframe, created_at, target_close_ts, predicted, predicted_dir, model_version, real, pass_fail, pnl, status FROM preds ORDER BY created_at DESC LIMIT ?", (n,))
    rows = cur.fetchall()
    cols = ["id","coin","timeframe","created_at","target_close_ts","predicted","predicted_dir","model_version","real","pass_fail","pnl","status"]
    conn.close()
    return [dict(zip(cols, r)) for r in rows]


def get_pending(db_path: Optional[str]=None):
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("SELECT id, coin, timeframe, target_close_ts, predicted, predicted_dir FROM preds WHERE status='waiting'")
    rows = cur.fetchall()
    conn.close()
    return rows


def mark_done(_id:int, real:float, pass_fail:str, pnl:float=0.0, db_path: Optional[str]=None):
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("UPDATE preds SET real=?, pass_fail=?, pnl=?, status='done' WHERE id=?", (real, pass_fail, float(pnl), _id))
    conn.commit()
    conn.close()


# initialize DB on import
init_db()

