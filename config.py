# config.py — central configuration (root directory)

import os

# === Directories ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "backend", "model")
DATA_DIR = os.path.join(BASE_DIR, "backend", "data")
DB_PATH = os.path.join(BASE_DIR, "metrics.db")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Ensure folders exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Symbols & intervals
COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT"]
TIMEFRAMES = ["1m", "3m", "5m", "15m"]

# Data cache freshness in minutes
CACHE_TTL_MINUTES = 5

# Optional: Binance API keys (for private endpoints only; public klines don't need keys)
# Set as environment variables in production
BINANCE_API_KEY = os.environ.get("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.environ.get("BINANCE_API_SECRET", "")
