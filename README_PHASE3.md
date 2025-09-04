Phase3 patch - MultiTask + Indicators + MTF + Audit

Files added/updated:
- backend/features_enhanced.py  (Bollinger, RSI, MACD, ATR, imbalance proxy)
- backend/mtf.py                (multi-timeframe helpers)
- backend/regime.py             (regime detection)
- backend/predictions_db.py     (sqlite logging)
- train_multitask.py            (multi-task trainer for 3m/5m/15m)
- streamlit_app.py              (patched UI & audit)
- train_all.sh                  (train all coins / multi-task)
- README_PHASE3.md

Quick steps:
1) Install dependencies (in venv):
   pip3 install -r requirements.txt
   (ensure xgboost, lightgbm if you want them; otherwise RF will be used)

2) Put CSVs at:
   backend/data/BTCUSDT_3m.csv
   backend/data/BTCUSDT_5m.csv
   backend/data/BTCUSDT_15m.csv
   (same for other coins)

   CSV must include columns: open,high,low,close,volume,timestamp (timestamp in ms)

3) Train one coin locally:
   python3 train_multitask.py BTCUSDT --rows 3000 --use_phase12

4) Or run all:
   ./train_all.sh

5) Run Streamlit:
   streamlit run streamlit_app.py

