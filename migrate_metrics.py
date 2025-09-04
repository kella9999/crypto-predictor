#!/usr/bin/env python3
"""
migrate_metrics.py

Add 'timestamp' column to metrics table if it does not exist, and copy values from 'created_ts'.
Safe to run multiple times.
"""
import sqlite3
import os
DB = "metrics.db"

def main(db_path=DB):
    if not os.path.exists(db_path):
        print("DB not found:", db_path)
        return
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(metrics)")
    cols = [row[1] for row in cur.fetchall()]
    print("Existing metrics columns:", cols)
    if 'timestamp' in cols:
        print("'timestamp' column already exists. Nothing to do.")
        conn.close()
        return
    try:
        cur.execute("ALTER TABLE metrics ADD COLUMN timestamp TEXT")
        if 'created_ts' in cols:
            cur.execute("UPDATE metrics SET timestamp = created_ts WHERE timestamp IS NULL")
        conn.commit()
        print("Added 'timestamp' and backfilled from 'created_ts' (if present).")
    except Exception as e:
        print("Migration failed:", e)
    finally:
        conn.close()

if __name__ == '__main__':
    main()
