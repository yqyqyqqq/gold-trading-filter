import numpy as np
import pandas as pd

def compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def compute_indicators(df: pd.DataFrame,
                       EMA_FAST, EMA_SLOW,
                       MACD_FAST, MACD_SLOW, MACD_SIGNAL,
                       ATR_PERIOD, ADX_PERIOD, RSI_PERIOD,
                       BB_PERIOD, BB_STD) -> pd.DataFrame:
    c = df["close"]
    h = df["high"]
    lo = df["low"]

    # EMA
    ema_fast = compute_ema(c, EMA_FAST)
    ema_slow = compute_ema(c, EMA_SLOW)
    df["ema_diff"] = (ema_fast - ema_slow) / c
    df["ema_fast"] = ema_fast
    df["ema_slow"] = ema_slow
    df["ema_cross"] = np.sign(ema_fast - ema_slow)

    # MACD
    macd_line   = compute_ema(c, MACD_FAST) - compute_ema(c, MACD_SLOW)
    signal_line = compute_ema(macd_line, MACD_SIGNAL)
    df["macd_hist"] = macd_line - signal_line


    
    return df.dropna().reset_index(drop=True)