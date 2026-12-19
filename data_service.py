from __future__ import annotations

import re

import numpy as np
import pandas as pd

from db import Price, SessionLocal, init_db


SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9][A-Z0-9.-]{0,19}$"
)


def normalize_symbol(symbol: str) -> str:
    """Clean and validate a stock symbol."""

    if not isinstance(symbol, str):
        raise ValueError("Stock symbol must be text.")

    normalized = symbol.upper().strip()

    if not normalized or not SYMBOL_PATTERN.fullmatch(normalized):
        raise ValueError(
            "Invalid stock symbol. Use 1-20 letters, "
            "numbers, dots, or hyphens."
        )

    return normalized


def _download_prices_with_source(
    symbol: str,
    period: str = "2y",
) -> tuple[pd.DataFrame, str]:
    """Download market data and report its source."""

    symbol = normalize_symbol(symbol)

    required_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    try:
        import yfinance as yf

        frame = yf.download(
            symbol,
            period=period,
            auto_adjust=True,
            progress=False,
        )

        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)

        frame = frame.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )

        if not frame.empty and all(
            column in frame.columns
            for column in required_columns
        ):
            result = (
                frame[required_columns]
                .dropna()
                .reset_index()
            )

            result = result.rename(
                columns={
                    result.columns[0]: "date",
                }
            )

            result["date"] = (
                pd.to_datetime(result["date"])
                .dt.tz_localize(None)
            )

            result["symbol"] = symbol

            return (
                result[
                    [
                        "symbol",
                        "date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                    ]
                ],
                "yahoo_finance",
            )

    except Exception:
        # The app remains usable if Yahoo Finance fails.
        pass

    return demo_prices(symbol), "demo"


def download_prices(
    symbol: str,
    period: str = "2y",
) -> pd.DataFrame:
    """Download prices and return only the DataFrame."""

    frame, _ = _download_prices_with_source(
        symbol,
        period,
    )

    return frame


def demo_prices(
    symbol: str,
    days: int = 520,
) -> pd.DataFrame:
    """Generate repeatable demo data."""

    symbol = normalize_symbol(symbol)

    seed = sum(
        ord(character)
        for character in symbol
    )

    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(
        end=pd.Timestamp.today().normalize(),
        periods=days,
    )

    returns = rng.normal(
        0.00035,
        0.018,
        size=days,
    )

    close = 100 * np.exp(
        np.cumsum(returns)
    )

    close = close * (
        1 + 0.03 * np.sin(
            np.arange(days) / 18
        )
    )

    open_prices = close * (
        1 + rng.normal(0, 0.004, days)
    )

    high = np.maximum(
        open_prices,
        close,
    ) * (
        1 + rng.uniform(0.001, 0.02, days)
    )

    low = np.minimum(
        open_prices,
        close,
    ) * (
        1 - rng.uniform(0.001, 0.02, days)
    )

    volume = rng.integers(
        100_000,
        2_000_000,
        days,
    ).astype(float)

    return pd.DataFrame(
        {
            "symbol": symbol,
            "date": dates,
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def save_prices(frame: pd.DataFrame) -> int:
    """Save real market prices locally."""

    init_db()

    if frame.empty:
        return 0

    symbol = normalize_symbol(
        str(frame["symbol"].iloc[0])
    )

    with SessionLocal() as session:
        session.query(Price).filter(
            Price.symbol == symbol
        ).delete()

        records = []

        for row in frame.itertuples(index=False):
            records.append(
                Price(
                    symbol=symbol,
                    date=pd.Timestamp(
                        row.date
                    ).to_pydatetime(),
                    open=float(row.open),
                    high=float(row.high),
                    low=float(row.low),
                    close=float(row.close),
                    volume=float(row.volume),
                )
            )

        session.add_all(records)
        session.commit()

    return len(records)


def load_prices_with_source(
    symbol: str,
) -> tuple[pd.DataFrame, str]:
    """
    Load prices and identify their source.

    Possible sources:
    - database
    - yahoo_finance
    - demo
    """

    symbol = normalize_symbol(symbol)

    init_db()

    with SessionLocal() as session:
        rows = (
            session.query(Price)
            .filter(Price.symbol == symbol)
            .order_by(Price.date)
            .all()
        )

    if rows:
        frame = pd.DataFrame(
            [
                {
                    key: getattr(row, key)
                    for key in [
                        "symbol",
                        "date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                    ]
                }
                for row in rows
            ]
        )

        return frame, "database"

    frame, source = _download_prices_with_source(
        symbol
    )

    if source == "yahoo_finance":
        save_prices(frame)

    return frame, source


def load_prices(symbol: str) -> pd.DataFrame:
    """Return only the price DataFrame."""

    frame, _ = load_prices_with_source(symbol)

    return frame