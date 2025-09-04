# backend/utils.py - utilities using central config

import os
import config

def ensure_dirs():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

def get_data_path(sym, iv):
    """Get path to data CSV."""
    return os.path.join(config.DATA_DIR, f"{sym}_{iv}.csv")

def get_model_path(sym, iv, typ='clf'):
    """Get path to model file, with type (e.g., 'clf', 'reg')."""
    return os.path.join(config.MODEL_DIR, f"{sym}_{iv}_{typ}.joblib")

ensure_dirs()
