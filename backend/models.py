# models.py - Model wrappers/placeholders

from xgboost import XGBClassifier, XGBRegressor

def make_classifier(**kwargs):
    return XGBClassifier(**kwargs)

def make_regressor(**kwargs):
    return XGBRegressor(**kwargs)
