# backend/app.py - FastAPI backend

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
import pandas as pd
import joblib

import config
from backend import data as data_module
from features import make_row_features

app = FastAPI(
    title="Crypto Predictor API",
    description="Backend API for predictions",
    version="1.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _align_features(X: pd.DataFrame, model) -> pd.DataFrame:
    """
    Ensure X columns match model's training feature names.
    """
    if hasattr(model, "feature_names_in_"):
        names = list(model.feature_names_in_)
        for c in names:
            if c not in X.columns:
                X[c] = 0.0
        X = X[names]
    return X

@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Crypto Predictor backend is running",
        "model_dir": config.MODEL_DIR,
        "data_dir": config.DATA_DIR
    }

@app.get("/predict")
def predict(symbol: str = "BTCUSDT", interval: str = "3m", threshold: float = 0.8):
    clf_path = os.path.join(config.MODEL_DIR, f"{symbol}_{interval}_clf.joblib")
    reg_path = os.path.join(config.MODEL_DIR, f"{symbol}_{interval}_reg.joblib")

    if not os.path.exists(clf_path) or not os.path.exists(reg_path):
        raise HTTPException(status_code=404, detail="Models not found. Please train them first.")

    try:
        df = data_module.get_historical_data(symbol, interval, limit=500, cache_ttl_minutes=1)
        if df is None or df.empty:
            raise HTTPException(status_code=503, detail="Failed to retrieve data.")

        Xp = pd.DataFrame([make_row_features(df)])
        if Xp is None or Xp.empty:
            raise HTTPException(status_code=503, detail="Not enough data to generate features.")

        # Load models
        clf = joblib.load(clf_path)
        reg = joblib.load(reg_path)

        # Align features
        Xp_aligned_clf = _align_features(Xp.copy(), clf)
        Xp_aligned_reg = _align_features(Xp.copy(), reg)

        proba_up = float(clf.predict_proba(Xp_aligned_clf)[:, 1][0])
        direction_pred = 1 if proba_up >= float(threshold) else 0

        price_pred = float(reg.predict(Xp_aligned_reg)[0])

        return {
            "symbol": symbol,
            "interval": interval,
            "threshold": float(threshold),
            "direction_prediction": direction_pred,
            "direction_confidence": proba_up,
            "price_prediction": price_pred,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
