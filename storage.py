# storage.py - Database for metrics and models

import sqlite3
import os
from datetime import datetime

DB_FILE = "metrics.db"

def _ts_now():
    return datetime.utcnow().isoformat()

def get_conn():
    os.makedirs(os.path.dirname(DB_FILE) or ".", exist_ok=True)
    return sqlite3.connect(DB_FILE, check_same_thread=False)

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT,
        interval TEXT,
        scope TEXT,
        metric_json TEXT,
        created_ts TEXT,
        timestamp TEXT
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS models (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT,
        interval TEXT,
        clf_path TEXT,
        reg_path TEXT,
        created_ts TEXT,
        notes TEXT
    )
    """)
    conn.commit()
    conn.close()

def log_metric(symbol, interval, scope, metric_json):
    """Insert a single metric row with current timestamp."""
    conn = get_conn()
    cur = conn.cursor()
    ts = _ts_now()
    cur.execute(
        "INSERT INTO metrics(symbol, interval, scope, metric_json, created_ts, timestamp) VALUES (?,?,?,?,?,?)",
        (symbol, interval, scope, metric_json, ts, ts)
    )
    conn.commit()
    conn.close()

def log_metrics(symbol, interval, scope, metric_json, created_ts=None):
    """Compatibility wrapper."""
    conn = get_conn()
    cur = conn.cursor()
    ts = created_ts or _ts_now()
    cur.execute(
        "INSERT INTO metrics(symbol, interval, scope, metric_json, created_ts, timestamp) VALUES (?,?,?,?,?,?)",
        (symbol, interval, scope, metric_json, ts, ts)
    )
    conn.commit()
    conn.close()

def fetch_metrics(symbol=None, interval=None, scope=None, limit=5):
    conn = get_conn()
    cur = conn.cursor()
    where = []
    args = []
    if symbol:
        where.append("symbol = ?")
        args.append(symbol)
    if interval:
        where.append("interval = ?")
        args.append(interval)
    if scope:
        where.append("scope = ?")
        args.append(scope)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    sql = f"SELECT id, symbol, interval, scope, metric_json, created_ts, timestamp FROM metrics {where_sql} ORDER BY ID DESC LIMIT ?"
    args.append(limit)
    cur.execute(sql, tuple(args))
    rows = cur.fetchall()
    conn.close()
    return rows

def save_model(symbol, interval, clf_path, reg_path, notes=""):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO models(symbol, interval, clf_path, reg_path, created_ts, notes) VALUES (?,?,?,?,?,?)",
        (symbol, interval, clf_path, reg_path, _ts_now(), notes)
    )
    conn.commit()
    conn.close()

def fetch_latest_models(limit=20):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT symbol, interval, clf_path, reg_path, created_ts, notes FROM models ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

init_db()
