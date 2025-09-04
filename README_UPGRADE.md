# Crypto Predictor — ML-first Upgrades

## What's new
- **Training with calibration** (isotonic) and **TimeSeriesSplit** cross-validation.
- **Backtesting** with walk-forward evaluation and SQLite logging.
- **Metrics dashboard** inside Streamlit (tabs).
- **Model registry** to track saved models.
- **Threshold control** for high-confidence classification decisions.

## Quick start
```bash
pip install -r requirements.txt
# requirements should include: streamlit fastapi uvicorn xgboost scikit-learn pandas matplotlib joblib ccxt requests
streamlit run streamlit_app.py
# in another terminal (optional API)
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Notes
- Public OHLCV (klines) do **not** require Binance API keys.
- If you want to test private endpoints, you may put keys in `config.py` (not recommended for production).

