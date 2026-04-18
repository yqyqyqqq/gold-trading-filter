import numpy as np
from model_training.train_lightgbm import FEATURES

def calibrate_conformal(model, calib, alpha):
    p_hat = model.predict_proba(calib[FEATURES])[:, 1]
    scores = 1 - p_hat
    n = len(scores)
    level = np.ceil((n+1)*(1-alpha))/n
    level = min(level, 1.0)
    q_hat = np.quantile(scores, level)
    return q_hat