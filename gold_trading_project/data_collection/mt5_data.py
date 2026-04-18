import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime

def fetch_ohlcv(symbol: str, timeframe: int,
                date_from: datetime, date_to: datetime) -> pd.DataFrame:
    """Fetch OHLCV data from MetaTrader 5."""
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

    rates = mt5.copy_rates_range(symbol, timeframe, date_from, date_to)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise ValueError(f"No data returned for {symbol}. Ensure MT5 is open and the symbol is available.")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"time": "datetime", "tick_volume": "volume"})
    df = df[["datetime", "open", "high", "low", "close", "volume"]].copy()
    df = df[df["datetime"].dt.dayofweek < 5]   # drop weekends
    df = df.reset_index(drop=True)
    return df