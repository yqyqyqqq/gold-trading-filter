from data_collection.mt5_data import fetch_ohlcv
from feature_signal.feature_engineering import compute_indicators
from feature_signal.signal_generator import generate_trade_signals
from model_training.train_lightgbm import train_lgbm
from model_training.conformal import calibrate_conformal
from backtesting.backtest import temporal_split, run_experiment
from backtesting.performance import print_results_table, plot_equity_curves, plot_drawdown_bar, plot_trade_frequency, plot_feature_importance

def main():
    df = fetch_ohlcv(SYMBOL, TIMEFRAME, DATE_START, DATE_END)
    df = compute_indicators(df, EMA_FAST, EMA_SLOW, MACD_FAST, MACD_SLOW, MACD_SIGNAL, ATR_PERIOD, ADX_PERIOD, RSI_PERIOD, BB_PERIOD, BB_STD)
    trades = generate_trade_signals(df, ADX_THRESHOLD, RSI_LONG_MAX, RSI_SHORT_MIN, RR_RATIO, ATR_SL_MULT, MAX_HOLD_BARS)
    train, calib, test = temporal_split(trades)
    model = train_lgbm(train, LGB_PARAMS)
    q_hats = {alpha: calibrate_conformal(model, calib, alpha) for alpha in ALPHA_LEVELS}
    results = run_experiment(test, model, q_hats)
    print_results_table(results)
    plot_equity_curves(results, test)
    plot_drawdown_bar(results)
    plot_trade_frequency(results)
    plot_feature_importance(model)

if __name__ == "__main__":
    main()