# backtesting/performance.py
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ── Print Results Table ─────────────────────────────────────────
def print_results_table(results: list):
    rows = []
    for r in results:
        rows.append({
            "Condition": r["Condition"],
            "N Trades": r["N_trades"],
            "Win Rate": f"{r['Win_Rate']:.2%}" if not np.isnan(r["Win_Rate"]) else "—",
            "Expectancy": f"{r['Expectancy']:.4f}R" if not np.isnan(r["Expectancy"]) else "—",
            "Profit Factor": f"{r['Profit_Factor']:.4f}" if not np.isnan(r["Profit_Factor"]) else "—",
            "Max Drawdown": f"{r['Max_Drawdown']:.2%}" if not np.isnan(r["Max_Drawdown"]) else "—",
            "Sharpe": f"{r['Sharpe']:.4f}" if not np.isnan(r["Sharpe"]) else "—",
        })

    df = pd.DataFrame(rows)
    print("\n" + "═" * 80)
    print("  MAIN RESULTS TABLE — Test Period")
    print("═" * 80)
    print(df.to_string(index=False))
    print("═" * 80 + "\n")

    # Save to CSV
    df.to_csv("results/main_results_table.csv", index=False)
    print("[Table] Saved: results/main_results_table.csv")
    return df

# ── Plot Equity Curves ─────────────────────────────────────────
def plot_equity_curves(results: list, test: pd.DataFrame):
    COLORS = {
        "Baseline": "#555555",
        "LGBM (p≥0.50)": "#2196F3",
        "CP α=0.1": "#FF9800",
        "CP α=0.05": "#4CAF50",
    }
    fig, ax = plt.subplots(figsize=(11, 5))
    for r in results:
        if "_returns" not in r or r["N_trades"] == 0:
            continue
        equity = np.cumsum(r["_returns"])
        color = COLORS.get(r["Condition"], "gray")
        ax.plot(equity, label=r["Condition"], color=color, linewidth=1.8)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Cumulative Equity Curves — Test Period", fontsize=13, fontweight="bold")
    ax.set_xlabel("Trade Number")
    ax.set_ylabel("Cumulative Return (R-multiples)")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_equity_curves.png", dpi=150)
    plt.close()
    print("[Plot] Saved: results/fig_equity_curves.png")

# ── Plot Max Drawdown ─────────────────────────────────────────
def plot_drawdown_bar(results: list):
    COLORS = {
        "Baseline": "#555555",
        "LGBM (p≥0.50)": "#2196F3",
        "CP α=0.1": "#FF9800",
        "CP α=0.05": "#4CAF50",
    }
    conds = [r["Condition"] for r in results if r["N_trades"] > 0]
    dds = [r["Max_Drawdown"] * 100 for r in results if r["N_trades"] > 0]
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
    print("[Plot] Saved: results/fig_max_drawdown.png")

# ── Plot Trade Frequency ───────────────────────────────────────
def plot_trade_frequency(results: list):
    COLORS = {
        "Baseline": "#555555",
        "LGBM (p≥0.50)": "#2196F3",
        "CP α=0.1": "#FF9800",
        "CP α=0.05": "#4CAF50",
    }
    conds = [r["Condition"] for r in results]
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
    print("[Plot] Saved: results/fig_trade_frequency.png")

# ── Plot Feature Importance ────────────────────────────────────
def plot_feature_importance(model, FEATURES):
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot(kind="barh", ax=ax, color="#2196F3", edgecolor="white")
    ax.set_title("LightGBM Feature Importance (gain)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_feature_importance.png", dpi=150)
    plt.close()
    print("[Plot] Saved: results/fig_feature_importance.png")