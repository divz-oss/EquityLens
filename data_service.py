from __future__ import annotations

from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

from db import Price, SessionLocal, init_db


def download_prices(symbol: str, period: str = "2y") -> pd.DataFrame:
    """Download market data. Falls back to deterministic demo data if unavailable."""
    symbol = symbol.upper().strip()
    try:
        import yfinance as yf

        frame = yf.download(symbol, period=period, auto_adjust=True, progress=False)
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame.rename(columns={"Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
        required = ["open", "high", "low", "close", "volume"]
        if not frame.empty and all(col in frame.columns for col in required):
            result = frame[required].dropna().reset_index()
            result = result.rename(columns={result.columns[0]: "date"})
            result["date"] = pd.to_datetime(result["date"]).dt.tz_localize(None)
            result["symbol"] = symbol
            return result[["symbol", "date", *required]]
    except Exception:
        pass
    return demo_prices(symbol)


def demo_prices(symbol: str, days: int = 520) -> pd.DataFrame:
    """Generate repeatable demo data so the app works without network access."""
    seed = sum(ord(ch) for ch in symbol)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    returns = rng.normal(0.00035, 0.018, size=days)
    close = 100 * np.exp(np.cumsum(returns))
    close = close * (1 + 0.03 * np.sin(np.arange(days) / 18))
    open_ = close * (1 + rng.normal(0, 0.004, days))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.02, days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.02, days))
    volume = rng.integers(100_000, 2_000_000, days).astype(float)
    return pd.DataFrame({"symbol": symbol, "date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": volume})


def save_prices(frame: pd.DataFrame) -> int:
    init_db()
    if frame.empty:
        return 0
    symbol = str(frame["symbol"].iloc[0]).upper()
    with SessionLocal() as session:
        session.query(Price).filter(Price.symbol == symbol).delete()
        records = []
        for row in frame.itertuples(index=False):
            records.append(Price(symbol=symbol, date=pd.Timestamp(row.date).to_pydatetime(), open=float(row.open), high=float(row.high), low=float(row.low), close=float(row.close), volume=float(row.volume)))
        session.add_all(records)
        session.commit()
    return len(records)


def load_prices(symbol: str) -> pd.DataFrame:
    init_db()
    with SessionLocal() as session:
        rows = session.query(Price).filter(Price.symbol == symbol.upper()).order_by(Price.date).all()
    if not rows:
        frame = download_prices(symbol)
        save_prices(frame)
        return frame
    return pd.DataFrame([{k: getattr(row, k) for k in ["symbol", "date", "open", "high", "low", "close", "volume"]} for row in rows])

