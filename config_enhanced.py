# config_enhanced.py - Enhanced configuration for advanced features
import os
from datetime import timedelta

class EnhancedConfig:
    # Base directories (extending your original config)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "backend", "model")
    DATA_DIR = os.path.join(BASE_DIR, "backend", "data")
    DB_PATH = os.path.join(BASE_DIR, "metrics.db")
    LOG_DIR = os.path.join(BASE_DIR, "logs")
    
    # Ensure folders exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Symbols & intervals (extended list)
    COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT", 
             "DOTUSDT", "DOGEUSDT", "AVAXUSDT", "MATICUSDT", "LTCUSDT", "LINKUSDT"]
    TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h"]
    
    # Data cache freshness
    CACHE_TTL_MINUTES = 5
    
    # Model parameters
    CLASSIFIER_MODELS = ['xgb', 'lgbm', 'catboost', 'rf']
    REGRESSOR_MODELS = ['xgb', 'lgbm', 'catboost', 'rf']
    
    # Feature parameters
    FEATURE_LOOKBACK = 50
    PREDICTION_HORIZON = 1
    
    # Training parameters
    INITIAL_TRAIN_SIZE = 800
    RETRAIN_INTERVAL = 100
    STEP_SIZE = 50
    HYPERPARAM_OPTIMIZATION_TRIALS = 30
    
    # Backtesting parameters
    INITIAL_BALANCE = 10000
    TRANSACTION_COST = 0.001  # 0.1% transaction cost
    
    # Risk management
    MAX_POSITION_SIZE = 0.1  # Max 10% of portfolio per trade
    STOP_LOSS = 0.05  # 5% stop loss
    TAKE_PROFIT = 0.1  # 10% take profit
    
    # Exchange configuration
    EXCHANGES = ['binance', 'bybit', 'kraken']  # Priority order
    EXCHANGE_RETRY_ATTEMPTS = 3
    EXCHANGE_TIMEOUT = 15  # seconds
    
    # Monitoring
    PERFORMANCE_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 
                          'mae', 'rmse', 'mape', 'sharpe_ratio', 'max_drawdown',
                          'profit_factor', 'expectancy']
    
    # Model registry
    MODEL_RETENTION_DAYS = 30  # Keep models for 30 days
    
    # API Keys (for multiple exchanges)
    BINANCE_API_KEY = os.environ.get("BINANCE_API_KEY", "")
    BINANCE_API_SECRET = os.environ.get("BINANCE_API_SECRET", "")
    BYBIT_API_KEY = os.environ.get("BYBIT_API_KEY", "")
    BYBIT_API_SECRET = os.environ.get("BYBIT_API_SECRET", "")
    KRAKEN_API_KEY = os.environ.get("KRAKEN_API_KEY", "")
    KRAKEN_API_SECRET = os.environ.get("KRAKEN_API_SECRET", "")
    
    @staticmethod
    def get_model_params(model_type='classifier'):
        """Get default parameters for each model type"""
        if model_type == 'classifier':
            return {
                'xgb': {
                    'max_depth': 6, 
                    'learning_rate': 0.1, 
                    'n_estimators': 300,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'eval_metric': 'logloss',
                    'use_label_encoder': False
                },
                'lgbm': {
                    'num_leaves': 31, 
                    'learning_rate': 0.1, 
                    'n_estimators': 300,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8
                },
                'catboost': {
                    'iterations': 300, 
                    'learning_rate': 0.1, 
                    'depth': 6,
                    'l2_leaf_reg': 3,
                    'verbose': False
                },
                'rf': {
                    'n_estimators': 300, 
                    'max_depth': None,
                    'min_samples_split': 2,
                    'min_samples_leaf': 1,
                    'n_jobs': -1
                }
            }
        else:
            return {
                'xgb': {
                    'max_depth': 6, 
                    'learning_rate': 0.1, 
                    'n_estimators': 300,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8
                },
                'lgbm': {
                    'num_leaves': 31, 
                    'learning_rate': 0.1, 
                    'n_estimators': 300,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8
                },
                'catboost': {
                    'iterations': 300, 
                    'learning_rate': 0.1, 
                    'depth': 6,
                    'l2_leaf_reg': 3,
                    'verbose': False
                },
                'rf': {
                    'n_estimators': 300, 
                    'max_depth': None,
                    'min_samples_split': 2,
                    'min_samples_leaf': 1,
                    'n_jobs': -1
                }
            }

# Create a global instance
enhanced_config = EnhancedConfig()
