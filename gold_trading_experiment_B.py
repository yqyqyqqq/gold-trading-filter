"""
Thesis Experiment Pipeline
Title: Enhancing Out-of-Sample Robustness of Rule-Based Trading Strategies
       via LightGBM Trade Filtering and Conformal Prediction
Author: Yuanqing Li

Requirements:
    pip install MetaTrader5 pandas numpy lightgbm scikit-learn matplotlib

Instructions:
    1. Open MetaTrader 5 and log into your demo account
    2. Run this script from terminal: python gold_trading_experiment.py
    3. Results will be saved to: results/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

# ── MT5 ────────────────────────────────────────────────────────────────────────
import MetaTrader5 as mt5
from datetime import datetime
import pytz

# ── ML ─────────────────────────────────────────────────────────────────────────
import lightgbm as lgb
from sklearn.metrics import classification_report

# ── Output folder ──────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 0.  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
SYMBOL        = "XAUUSD"
TIMEFRAME     = mt5.TIMEFRAME_M15

DATE_START    = datetime(2019, 1, 1, tzinfo=pytz.utc)
DATE_END      = datetime(2024, 12, 31, tzinfo=pytz.utc)

# Temporal splits (inclusive year boundaries)
TRAIN_END_YEAR = 2021
CALIB_YEAR     = 2022
TEST_START_YEAR= 2023

# Strategy parameters
EMA_FAST      = 20
EMA_SLOW      = 50
MACD_FAST     = 12
MACD_SLOW     = 26
MACD_SIGNAL   = 9
ADX_PERIOD    = 14
RSI_PERIOD    = 14
ATR_PERIOD    = 14
BB_PERIOD     = 20
BB_STD        = 2

ADX_THRESHOLD = 20          # minimum trend strength
RSI_LONG_MAX  = 70          # avoid overbought on longs
RSI_SHORT_MIN = 30          # avoid oversold on shorts

RR_RATIO      = 1.5         # take-profit = 1.5 × stop-loss
ATR_SL_MULT   = 1.0         # stop-loss = 1.0 × ATR
MAX_HOLD_BARS = 96          # max holding period (bars)

# LightGBM hyperparameters (fixed before evaluation)
LGB_PARAMS = {
    "objective":        "binary",
    "num_leaves":       31,
    "max_depth":        6,
    "learning_rate":    0.05,
    "n_estimators":     300,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "random_state":     42,
    "verbose":          -1,
}

# Conformal prediction error levels
ALPHA_LEVELS  = [0.10, 0.05]

# Fixed probability threshold for LightGBM-only condition
LGBM_THRESHOLD = 0.5

# Transaction cost (spread in price points, 1 point = $0.01 for XAUUSD)
SPREAD_POINTS = 20   # ~$0.20 spread, conservative estimate

# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════════════

def fetch_ohlcv(symbol: str, timeframe: int,
                date_from: datetime, date_to: datetime) -> pd.DataFrame:
    """Fetch OHLCV data from MetaTrader 5."""
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

    mt5.symbol_select(symbol, True)
    import time; time.sleep(5)
    rates = mt5.copy_rates_range(symbol, timeframe, date_from, date_to)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise ValueError(f"No data returned for {symbol}. "
                         "Ensure MT5 is open and the symbol is available.")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"time": "datetime", "tick_volume": "volume"})
    df = df[["datetime", "open", "high", "low", "close", "volume"]].copy()
    df = df[df["datetime"].dt.dayofweek < 5]   # drop weekend bars
    df = df.reset_index(drop=True)

    print(f"[Data] Fetched {len(df):,} H1 bars  "
          f"({df['datetime'].iloc[0].date()} → {df['datetime'].iloc[-1].date()})")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  TECHNICAL INDICATORS
# ══════════════════════════════════════════════════════════════════════════════

def compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]
    h = df["high"]
    lo = df["low"]

    # EMA
    ema_fast = compute_ema(c, EMA_FAST)
    ema_slow = compute_ema(c, EMA_SLOW)
    df["ema_diff"] = (ema_fast - ema_slow) / c          # normalised

    # MACD
    macd_line   = compute_ema(c, MACD_FAST) - compute_ema(c, MACD_SLOW)
    signal_line = compute_ema(macd_line, MACD_SIGNAL)
    df["macd_hist"] = macd_line - signal_line

    # ATR
    hl  = h - lo
    hcp = (h - c.shift(1)).abs()
    lcp = (lo - c.shift(1)).abs()
    tr  = pd.concat([hl, hcp, lcp], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=ATR_PERIOD, adjust=False).mean()

    # ADX
    dm_pos = (h - h.shift(1)).clip(lower=0)
    dm_neg = (lo.shift(1) - lo).clip(lower=0)
    dm_pos = dm_pos.where(dm_pos > dm_neg, 0)
    dm_neg = dm_neg.where(dm_neg > dm_pos, 0)
    atr14  = df["atr"]
    di_pos = 100 * compute_ema(dm_pos, ADX_PERIOD) / atr14
    di_neg = 100 * compute_ema(dm_neg, ADX_PERIOD) / atr14
    dx     = (100 * (di_pos - di_neg).abs() / (di_pos + di_neg + 1e-9))
    df["adx"] = compute_ema(dx, ADX_PERIOD)

    # RSI
    delta  = c.diff()
    gain   = delta.clip(lower=0).ewm(span=RSI_PERIOD, adjust=False).mean()
    loss   = (-delta.clip(upper=0)).ewm(span=RSI_PERIOD, adjust=False).mean()
    rs     = gain / (loss + 1e-9)
    df["rsi"] = 100 - 100 / (1 + rs)

    # Bollinger Band Width
    mb     = c.rolling(BB_PERIOD).mean()
    sigma  = c.rolling(BB_PERIOD).std()
    df["bbw"] = (2 * BB_STD * sigma) / (mb + 1e-9)

    # EMA crossover signal raw (+1 long, -1 short, 0 flat)
    ema_cross = np.sign(ema_fast - ema_slow)
    df["ema_cross"] = ema_cross

    # Store raw EMA for entry logic
    df["ema_fast"] = ema_fast
    df["ema_slow"] = ema_slow

    return df.dropna().reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  RULE-BASED SIGNAL GENERATOR + LABEL DEFINITION
# ══════════════════════════════════════════════════════════════════════════════

def generate_trade_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Entry conditions (long):
        - EMA fast crosses above EMA slow (crossover bar)
        - MACD histogram > 0 (momentum confirmation)
        - ADX >= threshold (trend strength)
        - RSI < RSI_LONG_MAX (not overbought)

    Entry conditions (short): mirror of above.

    Each signal is labelled:
        y = 1 if TP hit before SL within MAX_HOLD_BARS
        y = 0 otherwise
    """
    records = []
    closes  = df["close"].values
    highs   = df["high"].values
    lows    = df["low"].values
    n       = len(df)

    for i in range(1, n - MAX_HOLD_BARS - 1):
        prev_cross = df["ema_cross"].iloc[i - 1]
        curr_cross = df["ema_cross"].iloc[i]

        # Detect fresh crossover
        if curr_cross == prev_cross:
            continue

        direction = curr_cross   # +1 long, -1 short
        if direction == 0:
            continue

        # Filter conditions
        adx_ok   = df["adx"].iloc[i]  >= ADX_THRESHOLD
        macd_ok  = (direction * df["macd_hist"].iloc[i]) > 0
        rsi_val  = df["rsi"].iloc[i]
        rsi_ok   = (direction == 1 and rsi_val < RSI_LONG_MAX) or \
                   (direction == -1 and rsi_val > RSI_SHORT_MIN)

        if not (adx_ok and macd_ok and rsi_ok):
            continue

        entry_price = closes[i]
        atr_val     = df["atr"].iloc[i]
        sl_dist     = ATR_SL_MULT * atr_val
        tp_dist     = RR_RATIO * sl_dist

        if direction == 1:
            sl = entry_price - sl_dist
            tp = entry_price + tp_dist
        else:
            sl = entry_price + sl_dist
            tp = entry_price - tp_dist

        # Label: scan next MAX_HOLD_BARS bars
        label = 0
        for j in range(i + 1, min(i + MAX_HOLD_BARS + 1, n)):
            if direction == 1:
                if highs[j] >= tp:
                    label = 1
                    break
                if lows[j] <= sl:
                    label = 0
                    break
            else:
                if lows[j] <= tp:
                    label = 1
                    break
                if highs[j] >= sl:
                    label = 0
                    break

        records.append({
            "datetime":    df["datetime"].iloc[i],
            "direction":   direction,
            "entry_price": entry_price,
            "sl":          sl,
            "tp":          tp,
            "atr":         atr_val,
            "ema_diff":    df["ema_diff"].iloc[i],
            "macd_hist":   df["macd_hist"].iloc[i],
            "adx":         df["adx"].iloc[i],
            "rsi":         df["rsi"].iloc[i],
            "bbw":         df["bbw"].iloc[i],
            "label":       label,
        })

    trades = pd.DataFrame(records)
    print(f"[Signals] Total signals generated: {len(trades):,}  "
          f"(win rate raw: {trades['label'].mean():.2%})")
    return trades


# ══════════════════════════════════════════════════════════════════════════════
# 4.  TEMPORAL SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def temporal_split(trades: pd.DataFrame):
    year = trades["datetime"].dt.year
    train = trades[year <= TRAIN_END_YEAR].copy()
    calib = trades[year == CALIB_YEAR].copy()
    test  = trades[year >= TEST_START_YEAR].copy()
    print(f"[Split]  Train: {len(train):>4}  Calib: {len(calib):>4}  Test: {len(test):>4}")
    return train, calib, test


# ══════════════════════════════════════════════════════════════════════════════
# 5.  LIGHTGBM TRAINING
# ══════════════════════════════════════════════════════════════════════════════

FEATURES = ["ema_diff", "macd_hist", "adx", "rsi", "atr", "bbw"]

def train_lgbm(train: pd.DataFrame) -> lgb.LGBMClassifier:
    X = train[FEATURES]
    y = train["label"]

    # Handle class imbalance
    neg, pos = (y == 0).sum(), (y == 1).sum()
    scale = neg / pos if pos > 0 else 1.0

    params = LGB_PARAMS.copy()
    params["scale_pos_weight"] = scale

    model = lgb.LGBMClassifier(**params)
    model.fit(X, y)

    print(f"[LGBM]   Trained on {len(train)} samples  "
          f"(pos/neg balance → scale_pos_weight={scale:.2f})")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CONFORMAL PREDICTION CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

def calibrate_conformal(model: lgb.LGBMClassifier,
                         calib: pd.DataFrame,
                         alpha: float) -> float:
    """
    Split conformal prediction.
    Nonconformity score: s_i = 1 - p_hat_i
    Threshold: (1-alpha)-quantile with finite-sample correction.
    Returns q_hat (the conformal threshold on nonconformity scores).
    """
    p_hat  = model.predict_proba(calib[FEATURES])[:, 1]
    scores = 1 - p_hat    # nonconformity scores
    n      = len(scores)
    level  = np.ceil((n + 1) * (1 - alpha)) / n
    level  = min(level, 1.0)
    q_hat  = np.quantile(scores, level)
    exec_thresh = 1 - q_hat   # equivalent probability threshold
    print(f"[CP]     α={alpha:.2f}  →  q_hat={q_hat:.4f}  "
          f"(execute if p_hat ≥ {exec_thresh:.4f})")
    return q_hat


# ══════════════════════════════════════════════════════════════════════════════
# 7.  BACKTESTING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(trades: pd.DataFrame, condition_name: str) -> dict:
    """Compute the 5 performance metrics from a filtered trade DataFrame."""
    if len(trades) == 0:
        return {
            "Condition": condition_name, "N_trades": 0,
            "Win_Rate": np.nan, "Expectancy": np.nan,
            "Profit_Factor": np.nan, "Max_Drawdown": np.nan,
            "Sharpe": np.nan,
        }

    # Returns in R-multiples (win = +1.5R, loss = -1.0R, accounting for spread)
    spread_r = SPREAD_POINTS * 0.01 / trades["atr"].mean()   # spread in R units
    r_win    =  RR_RATIO - spread_r
    r_loss   = -1.0      - spread_r

    returns  = np.where(trades["label"] == 1, r_win, r_loss)

    win_rate = (trades["label"] == 1).mean()
    expect   = returns.mean()
    gross_p  = returns[returns > 0].sum()
    gross_l  = abs(returns[returns < 0].sum())
    pf       = gross_p / gross_l if gross_l > 0 else np.inf

    # Equity curve for drawdown
    equity   = np.cumsum(returns)
    peak     = np.maximum.accumulate(equity)
    dd       = (peak - equity) / (np.abs(peak) + 1e-9)
    max_dd   = dd.max()

    sharpe   = expect / (returns.std() + 1e-9)

    return {
        "Condition":     condition_name,
        "N_trades":      len(trades),
        "Win_Rate":      round(win_rate, 4),
        "Expectancy":    round(expect, 4),
        "Profit_Factor": round(pf, 4),
        "Max_Drawdown":  round(max_dd, 4),
        "Sharpe":        round(sharpe, 4),
        "_returns":      returns,   # kept for equity curve plots
    }


def run_experiment(test: pd.DataFrame,
                   model: lgb.LGBMClassifier,
                   q_hats: dict) -> list:
    """
    Run all 4 experimental conditions on the test set.
    Returns list of metric dicts.
    """
    results = []

    # ── Condition 1: Baseline (no filter) ────────────────────────────────────
    r1 = compute_metrics(test, "Baseline")
    results.append(r1)

    # Predict probabilities once
    p_hat = model.predict_proba(test[FEATURES])[:, 1]
    test  = test.copy()
    test["p_hat"] = p_hat

    # ── Condition 2: LightGBM-only (p > 0.5) ─────────────────────────────────
    lgbm_only = test[test["p_hat"] >= LGBM_THRESHOLD]
    r2 = compute_metrics(lgbm_only, "LGBM (p≥0.50)")
    results.append(r2)

    # ── Conditions 3 & 4: Conformal Prediction ────────────────────────────────
    for alpha, q_hat in q_hats.items():
        exec_thresh = 1 - q_hat
        cp_trades   = test[test["p_hat"] >= exec_thresh]
        label       = f"CP α={alpha}"
        r = compute_metrics(cp_trades, label)
        results.append(r)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# 8.  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "Baseline":      "#555555",
    "LGBM (p≥0.50)": "#2196F3",
    "CP α=0.1":      "#FF9800",
    "CP α=0.05":     "#4CAF50",
}

def plot_equity_curves(results: list, test: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 5))

    for r in results:
        if "_returns" not in r or r["N_trades"] == 0:
            continue
        equity = np.cumsum(r["_returns"])
        color  = COLORS.get(r["Condition"], "gray")
        ax.plot(equity, label=r["Condition"], color=color, linewidth=1.8)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Cumulative Equity Curves — Test Period (2023–2024)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Trade Number")
    ax.set_ylabel("Cumulative Return (R-multiples)")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_equity_curves.png", dpi=150)
    plt.close()
    print("[Plot]   Saved: results/fig_equity_curves.png")


def plot_drawdown_bar(results: list):
    conds  = [r["Condition"] for r in results if r["N_trades"] > 0]
    dds    = [r["Max_Drawdown"] * 100 for r in results if r["N_trades"] > 0]
    colors = [COLORS.get(c, "gray") for c in conds]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(conds, dds, color=colors, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title("Maximum Drawdown by Condition", fontsize=13, fontweight="bold")
    ax.set_ylabel("Max Drawdown (%)")
    ax.set_ylim(0, max(dds) * 1.3 if dds else 1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_max_drawdown.png", dpi=150)
    plt.close()
    print("[Plot]   Saved: results/fig_max_drawdown.png")


def plot_trade_frequency(results: list):
    conds  = [r["Condition"] for r in results]
    counts = [r["N_trades"] for r in results]
    colors = [COLORS.get(c, "gray") for c in conds]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(conds, counts, color=colors, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_title("Trade Frequency by Filtering Condition", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Trades (Test Set)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_trade_frequency.png", dpi=150)
    plt.close()
    print("[Plot]   Saved: results/fig_trade_frequency.png")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════

def print_results_table(results: list):
    rows = []
    for r in results:
        rows.append({
            "Condition":     r["Condition"],
            "N Trades":      r["N_trades"],
            "Win Rate":      f"{r['Win_Rate']:.2%}"      if not np.isnan(r["Win_Rate"])      else "—",
            "Expectancy":    f"{r['Expectancy']:.4f}R"   if not np.isnan(r["Expectancy"])    else "—",
            "Profit Factor": f"{r['Profit_Factor']:.4f}" if not np.isnan(r["Profit_Factor"]) else "—",
            "Max Drawdown":  f"{r['Max_Drawdown']:.2%}"  if not np.isnan(r["Max_Drawdown"])  else "—",
            "Sharpe":        f"{r['Sharpe']:.4f}"         if not np.isnan(r["Sharpe"])        else "—",
        })

    df = pd.DataFrame(rows)
    print("\n" + "═" * 80)
    print("  MAIN RESULTS TABLE — Test Period (2023–2024)")
    print("═" * 80)
    print(df.to_string(index=False))
    print("═" * 80 + "\n")

    # Save to CSV
    df.to_csv("results/main_results_table.csv", index=False)
    print("[Table]  Saved: results/main_results_table.csv")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 10. FEATURE IMPORTANCE (SHAP-style via LightGBM built-in)
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(model: lgb.LGBMClassifier):
    imp = pd.Series(
        model.feature_importances_,
        index=FEATURES
    ).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot(kind="barh", ax=ax, color="#2196F3", edgecolor="white")
    ax.set_title("LightGBM Feature Importance (gain)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_feature_importance.png", dpi=150)
    plt.close()
    print("[Plot]   Saved: results/fig_feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 60)
    print("  GOLD TRADING EXPERIMENT — LightGBM + Conformal Prediction")
    print("═" * 60 + "\n")

    # 1. Fetch data
    df = fetch_ohlcv(SYMBOL, TIMEFRAME, DATE_START, DATE_END)

    # 2. Compute indicators
    df = compute_indicators(df)

    # 3. Generate signals + labels
    trades = generate_trade_signals(df)

    if len(trades) < 100:
        raise ValueError("Too few trades generated — check MT5 symbol availability.")

    # 4. Temporal split
    train, calib, test = temporal_split(trades)

    # 5. Train LightGBM
    model = train_lgbm(train)

    # 6. Conformal calibration
    q_hats = {}
    for alpha in ALPHA_LEVELS:
        q_hats[alpha] = calibrate_conformal(model, calib, alpha)

    # 7. Run experiment
    results = run_experiment(test, model, q_hats)

    # 8. Print & save results table
    print_results_table(results)

    # 9. Plots
    plot_equity_curves(results, test)
    plot_drawdown_bar(results)
    plot_trade_frequency(results)
    plot_feature_importance(model)

    print("\n[Done]  All outputs saved to: results/")
    print("        → main_results_table.csv")
    print("        → fig_equity_curves.png")
    print("        → fig_max_drawdown.png")
    print("        → fig_trade_frequency.png")
    print("        → fig_feature_importance.png\n")


if __name__ == "__main__":
    main()
