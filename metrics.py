# metrics.py — utility metrics for classification & regression
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, mean_absolute_error, mean_squared_error

def classification_metrics(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    out = {}
    out['accuracy'] = float(accuracy_score(y_true, y_pred))
    out['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
    out['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
    out['f1'] = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        out['roc_auc'] = float(roc_auc_score(y_true, y_proba))
    except Exception:
        out['roc_auc'] = None
    cm = confusion_matrix(y_true, y_pred).tolist()
    out['confusion_matrix'] = cm
    return out

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mape = float(np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true))) * 100)
    return {'mae': float(mae), 'rmse': float(rmse), 'mape': mape}
