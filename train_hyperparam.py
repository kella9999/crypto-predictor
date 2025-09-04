# Hyperparameter search script (example) - uses scikit-learn RandomizedSearchCV with XGBoost and LightGBM
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import accuracy_score

def run_search(X, y, task='clf', n_iter=20):
    if task == 'clf':
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        param_dist = {
            'n_estimators': [50,100,200,300],
            'max_depth': [3,4,6,8],
            'learning_rate': [0.01,0.05,0.1,0.2],
            'subsample': [0.6,0.8,1.0]
        }
    else:
        model = XGBRegressor()
        param_dist = {
            'n_estimators': [50,100,200],
            'max_depth': [3,5,7],
            'learning_rate': [0.01,0.05,0.1]
        }
    tscv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(model, param_distributions=param_dist, n_iter=n_iter, cv=tscv, scoring=None, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_

if __name__ == '__main__':
    print("This is a helper script. Import run_search() from your training pipeline.")