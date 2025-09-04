# train_enhanced.py - Updated to align with train.py features and saving

import os
import sys
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_squared_error
import argparse

import config
from backend.utils import get_data_path, get_model_path
from features import generate_supervised

def train_model(coin, interval, debug=False):
    data_path = get_data_path(coin, interval)
    clf_path = get_model_path(coin, interval, typ="clf")
    reg_path = get_model_path(coin, interval, typ="reg")

    print(f"=== Training {coin} {interval} ===")
    print(f"Using {data_path} -> {clf_path} and {reg_path}")

    if not os.path.exists(data_path):
        print(f"❌ Data file {data_path} not found, skipping.")
        return

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows from {data_path}")

    if len(df) < 100:
        print("❌ Not enough rows to train.")
        return

    X, y_cls, y_reg, feature_names = generate_supervised(df)
    if X is None or X.empty:
        print("❌ Failed to generate features.")
        return

    # Train-test split (time-series aware, no shuffle)
    X_train, X_test, y_cls_train, y_cls_test = train_test_split(X, y_cls, test_size=0.2, shuffle=False)
    _, _, y_reg_train, y_reg_test = train_test_split(X, y_reg, test_size=0.2, shuffle=False)

    # Train classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_cls_train)

    # Evaluate classifier
    y_cls_pred = clf.predict(X_test)
    print("📊 Classification report:")
    print(classification_report(y_cls_test, y_cls_pred))

    # Save classifier
    joblib.dump(clf, clf_path)
    print(f"✅ Saved classifier to {clf_path}")

    # Train regressor
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train, y_reg_train)

    # Evaluate regressor
    y_reg_pred = reg.predict(X_test)
    mse = mean_squared_error(y_reg_test, y_reg_pred)
    print(f"📊 Regression MSE: {mse:.4f}")

    # Save regressor
    joblib.dump(reg, reg_path)
    print(f"✅ Saved regressor to {reg_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("coin", help="Coin symbol, e.g. BTCUSDT")
    parser.add_argument("interval", help="Interval, e.g. 1m, 3m, 5m")
    parser.add_argument("--debug", action="store_true", help="Enable debug logs")
    args = parser.parse_args()

    train_model(args.coin, args.interval, debug=args.debug)



# --- Ensemble training and XGBoost continuation helpers --- 
import os
import joblib
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

MODEL_ROOT = os.path.join("backend","model")
os.makedirs(MODEL_ROOT, exist_ok=True)

def save_model(obj, path):
    joblib.dump(obj, path)
    return path

def train_ensemble(X, y_cls, X_reg=None, y_reg=None, sym="BTCUSDT", iv="5m", n_splits=3):
    """
    Train an ensemble of XGBoost and LightGBM for classification (direction) and regression (price).
    Saves models to backend/model/{sym}_{iv}_clf.joblib and _reg.joblib
    Returns dict with metrics.
    """
    results = {}
    # classification
    clf_models = {}
    if xgb is not None:
        xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_jobs=1)
        xgb_clf.fit(X, y_cls)
        clf_models['xgb'] = xgb_clf
    if lgb is not None:
        lgb_clf = lgb.LGBMClassifier()
        lgb_clf.fit(X, y_cls)
        clf_models['lgb'] = lgb_clf

    # stacking classifier if we have >1
    final_clf = None
    if len(clf_models) == 0:
        final_clf = None
    elif len(clf_models) == 1:
        final_clf = list(clf_models.values())[0]
    else:
        estimators = [(k,v) for k,v in clf_models.items()]
        final_clf = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(), cv=TimeSeriesSplit(n_splits=n_splits))
        final_clf.fit(X, y_cls)

    # regression
    final_reg = None
    if X_reg is not None and y_reg is not None:
        reg_models = {}
        if xgb is not None:
            xgb_reg = xgb.XGBRegressor()
            xgb_reg.fit(X_reg, y_reg)
            reg_models['xgb'] = xgb_reg
        if lgb is not None:
            lgb_reg = lgb.LGBMRegressor()
            lgb_reg.fit(X_reg, y_reg)
            reg_models['lgb'] = lgb_reg
        if len(reg_models)==1:
            final_reg = list(reg_models.values())[0]
        elif len(reg_models)>1:
            estim = [(k,v) for k,v in reg_models.items()]
            final_reg = StackingRegressor(estimators=estim, final_estimator=LinearRegression(), cv=TimeSeriesSplit(n_splits=n_splits))
            final_reg.fit(X_reg, y_reg)

    # evaluate on a small holdout if possible
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y_cls, test_size=0.2, shuffle=False)
        pred = final_clf.predict(Xte) if final_clf is not None else np.zeros(len(Xte))
        acc = accuracy_score(yte, pred)
        results['clf_accuracy'] = float(acc)
    except Exception:
        results['clf_accuracy'] = None

    if final_reg is not None and X_reg is not None:
        try:
            Xtr, Xte, ytr, yte = train_test_split(X_reg, y_reg, test_size=0.2, shuffle=False)
            ypred = final_reg.predict(Xte)
            mse = mean_squared_error(yte, ypred)
            results['reg_mse'] = float(mse)
        except Exception:
            results['reg_mse'] = None

    # save models
    if final_clf is not None:
        clf_path = os.path.join(MODEL_ROOT, f"{sym}_{iv}_clf.joblib")
        save_model(final_clf, clf_path)
        results['clf_path'] = clf_path
    if final_reg is not None:
        reg_path = os.path.join(MODEL_ROOT, f"{sym}_{iv}_reg.joblib")
        save_model(final_reg, reg_path)
        results['reg_path'] = reg_path

    return results

def continue_xgboost_training(existing_model_path, dtrain, num_boost_round=50, params=None, save_path=None):
    """
    Continue training an XGBoost model using xgb.train with xgb_model param.
    dtrain: xgboost.DMatrix
    """
    if xgb is None:
        raise RuntimeError("xgboost not available in environment")
    params = params or {'objective':'binary:logistic', 'eval_metric':'logloss'}
    # load existing
    bst = xgb.Booster()
    bst.load_model(existing_model_path)
    # continue training
    bst = xgb.train(params, dtrain, num_boost_round=num_boost_round, xgb_model=bst)
    out_path = save_path or existing_model_path.replace(".model",".cont.model")
    bst.save_model(out_path)
    return out_path

# Helper to prepare arrays from DataFrame, uses features_enhanced.prepare_features if available
def prepare_Xy_from_csv(csv_path, target_direction_col='target_dir', target_price_col='target_price'):
    import pandas as pd
    from backend.features_enhanced import prepare_features
    df = pd.read_csv(csv_path)
    dfp = prepare_features(df)
    # assume labels are present; otherwise compute simple direction
    if target_direction_col not in dfp.columns and 'close' in dfp.columns:
        dfp[target_direction_col] = (dfp['close'].shift(-1) > dfp['close']).astype(int)
    X = dfp.select_dtypes(include=[float,int]).drop(columns=[c for c in ['close','open','high','low','volume'] if c in dfp.columns], errors='ignore')
    y_cls = dfp[target_direction_col].astype(int)
    y_reg = dfp[target_price_col] if target_price_col in dfp.columns else None
    return X, y_cls, X if y_reg is not None else None, y_reg

