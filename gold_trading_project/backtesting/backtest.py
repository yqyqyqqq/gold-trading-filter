# backtesting/backtest.py
import pandas as pd
import numpy as np

# ── Temporal Split ────────────────────────────────────────────────
def temporal_split(trades: pd.DataFrame, train_end_year=2021, calib_year=2022, test_start_year=2023):
    year = trades["datetime"].dt.year
    train = trades[year <= train_end_year].copy()
    calib = trades[year == calib_year].copy()
    test  = trades[year >= test_start_year].copy()
    print(f"[Split]  Train: {len(train):>4}  Calib: {len(calib):>4}  Test: {len(test):>4}")
    return train, calib, test

# ── Compute Metrics ─────────────────────────────────────────────
def compute_metrics(trades: pd.DataFrame, condition_name: str, RR_RATIO=1.5, SPREAD_POINTS=20):
    if len(trades) == 0:
        return {
            "Condition": condition_name, "N_trades": 0,
            "Win_Rate": np.nan, "Expectancy": np.nan,
            "Profit_Factor": np.nan, "Max_Drawdown": np.nan,
            "Sharpe": np.nan,
        }

    # Returns in R-multiples
    spread_r = SPREAD_POINTS * 0.01 / trades["atr"].mean()   # spread in R units
    r_win    = RR_RATIO - spread_r
    r_loss   = -1.0 - spread_r

    returns = np.where(trades["label"] == 1, r_win, r_loss)

    win_rate = (trades["label"] == 1).mean()
    expect = returns.mean()
    gross_p = returns[returns > 0].sum()
    gross_l = abs(returns[returns < 0].sum())
    pf = gross_p / gross_l if gross_l > 0 else np.inf

    # Equity curve for drawdown
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / (np.abs(peak) + 1e-9)
    max_dd = dd.max()
    sharpe = expect / (returns.std() + 1e-9)

    return {
        "Condition": condition_name,
        "N_trades": len(trades),
        "Win_Rate": round(win_rate, 4),
        "Expectancy": round(expect, 4),
        "Profit_Factor": round(pf, 4),
        "Max_Drawdown": round(max_dd, 4),
        "Sharpe": round(sharpe, 4),
        "_returns": returns,  # kept for plotting
    }

# ── Run Experiment ─────────────────────────────────────────────
def run_experiment(test: pd.DataFrame, model, q_hats: dict, FEATURES=None, LGBM_THRESHOLD=0.5):
    results = []

    # Condition 1: Baseline
    r1 = compute_metrics(test, "Baseline")
    results.append(r1)

    # Predict probabilities once
    p_hat = model.predict_proba(test[FEATURES])[:, 1]
    test = test.copy()
    test["p_hat"] = p_hat

    # Condition 2: LGBM-only
    lgbm_only = test[test["p_hat"] >= LGBM_THRESHOLD]
    r2 = compute_metrics(lgbm_only, "LGBM (p≥0.50)")
    results.append(r2)

    # Condition 3 & 4: Conformal Prediction
    for alpha, q_hat in q_hats.items():
        exec_thresh = 1 - q_hat
        cp_trades = test[test["p_hat"] >= exec_thresh]
        label = f"CP α={alpha}"
        r = compute_metrics(cp_trades, label)
        results.append(r)

    return results