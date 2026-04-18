import pandas as pd

def generate_trade_signals(df: pd.DataFrame,
                           ADX_THRESHOLD, RSI_LONG_MAX, RSI_SHORT_MIN,
                           RR_RATIO, ATR_SL_MULT, MAX_HOLD_BARS) -> pd.DataFrame:
    records = []
    closes = df["close"].values
    highs  = df["high"].values
    lows   = df["low"].values
    n      = len(df)

    for i in range(1, n - MAX_HOLD_BARS - 1):
        prev_cross = df["ema_cross"].iloc[i - 1]
        curr_cross = df["ema_cross"].iloc[i]
        if curr_cross == prev_cross: continue
        direction = curr_cross
        if direction == 0: continue

        adx_ok = df["adx"].iloc[i] >= ADX_THRESHOLD
        macd_ok = (direction * df["macd_hist"].iloc[i]) > 0
        rsi_val = df["rsi"].iloc[i]
        rsi_ok = (direction == 1 and rsi_val < RSI_LONG_MAX) or (direction == -1 and rsi_val > RSI_SHORT_MIN)
        if not (adx_ok and macd_ok and rsi_ok): continue

        entry_price = closes[i]
        atr_val     = df["atr"].iloc[i]
        sl_dist     = ATR_SL_MULT * atr_val
        tp_dist     = RR_RATIO * sl_dist
        sl = entry_price - sl_dist if direction == 1 else entry_price + sl_dist
        tp = entry_price + tp_dist if direction == 1 else entry_price - tp_dist

        label = 0
        for j in range(i+1, min(i+MAX_HOLD_BARS+1, n)):
            if direction == 1 and highs[j] >= tp: label=1; break
            if direction == 1 and lows[j] <= sl: label=0; break
            if direction == -1 and lows[j] <= tp: label=1; break
            if direction == -1 and highs[j] >= sl: label=0; break

        records.append({
            "datetime": df["datetime"].iloc[i],
            "direction": direction,
            "entry_price": entry_price,
            "sl": sl,
            "tp": tp,
            "atr": atr_val,
            "ema_diff": df["ema_diff"].iloc[i],
            "macd_hist": df["macd_hist"].iloc[i],
            "adx": df["adx"].iloc[i],
            "rsi": df["rsi"].iloc[i],
            "bbw": df["bbw"].iloc[i],
            "label": label
        })

    return pd.DataFrame(records)