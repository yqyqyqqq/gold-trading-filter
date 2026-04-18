import lightgbm as lgb

FEATURES = ["ema_diff", "macd_hist", "adx", "rsi", "atr", "bbw"]

def train_lgbm(train, LGB_PARAMS):
    X = train[FEATURES]
    y = train["label"]
    scale = (y==0).sum() / (y==1).sum()
    params = LGB_PARAMS.copy()
    params["scale_pos_weight"] = scale
    model = lgb.LGBMClassifier(**params)
    model.fit(X, y)
    return model