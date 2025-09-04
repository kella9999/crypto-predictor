# model.py - Model load/save helpers

import joblib
import os

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)

def load_model(path):
    if not os.path.exists(path):
        return None
    return joblib.load(path)
