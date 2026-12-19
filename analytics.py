from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def add_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = (
        prices.copy()
        .sort_values("date")
        .reset_index(drop=True)
    )

    close = df["close"]

    df["return"] = close.pct_change()

    df["sma_20"] = close.rolling(20).mean()

    df["sma_50"] = close.rolling(50).mean()

    df["ema_20"] = close.ewm(
        span=20,
        adjust=False,
    ).mean()

    delta = close.diff()

    gain = (
        delta.clip(lower=0)
        .rolling(14)
        .mean()
    )

    loss = (
        -delta.clip(upper=0)
    ).rolling(14).mean()

    rs = gain / loss.replace(0, np.nan)

    df["rsi_14"] = 100 - (
        100 / (1 + rs)
    )

    df["volatility_20"] = (
        df["return"]
        .rolling(20)
        .std()
        * np.sqrt(252)
    )

    df["volume_change"] = (
        df["volume"].pct_change()
    )

    future_close = close.shift(-5)

    df["target"] = np.where(
        future_close.notna(),
        (future_close > close).astype(int),
        np.nan,
    )

    return df


def risk_metrics(prices: pd.DataFrame) -> dict:
    returns = (
        prices["close"]
        .pct_change()
        .dropna()
    )

    if returns.empty:
        return {}

    equity = (1 + returns).cumprod()

    drawdown = (
        equity / equity.cummax()
    ) - 1

    annual_return = float(
        equity.iloc[-1]
        ** (252 / len(returns))
        - 1
    )

    annual_volatility = float(
        returns.std() * np.sqrt(252)
    )

    sharpe_ratio = (
        float(
            (
                returns.mean()
                / returns.std()
            )
            * np.sqrt(252)
        )
        if returns.std()
        else 0.0
    )

    return {
        "latest_price": float(
            prices["close"].iloc[-1]
        ),
        "total_return": float(
            equity.iloc[-1] - 1
        ),
        "annualized_return": annual_return,
        "annualized_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio,
        "maximum_drawdown": float(
            drawdown.min()
        ),
        "best_day": float(
            returns.max()
        ),
        "worst_day": float(
            returns.min()
        ),
    }


def train_direction_model(
    prices: pd.DataFrame,
) -> dict:
    features = [
        "return",
        "sma_20",
        "sma_50",
        "ema_20",
        "rsi_14",
        "volatility_20",
        "volume_change",
    ]

    feature_frame = add_features(prices)

    df = feature_frame.dropna(
        subset=[*features, "target"]
    ).copy()

    if len(df) < 80:
        return {
            "error": (
                "Not enough observations "
                "after feature engineering."
            )
        }

    split = int(len(df) * 0.8)

    x_train = df[features].iloc[:split]
    x_test = df[features].iloc[split:]

    y_train = (
        df["target"]
        .iloc[:split]
        .astype(int)
    )

    y_test = (
        df["target"]
        .iloc[split:]
        .astype(int)
    )

    if y_train.nunique() < 2:
        return {
            "error": (
                "The training data contains "
                "only one target class."
            )
        }

    model = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scale",
                StandardScaler(),
            ),
            (
                "model",
                LogisticRegression(
                    solver="liblinear",
                    max_iter=1000,
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    majority_class = int(
        y_train.mode().iloc[0]
    )

    baseline_predictions = np.full(
        len(y_test),
        majority_class,
    )

    latest_features = (
        feature_frame
        .dropna(subset=features)
        .iloc[[-1]][features]
    )

    probability = float(
        model.predict_proba(
            latest_features
        )[0, 1]
    )

    return {
        "model": "logistic_regression",
        "test_accuracy": float(
            accuracy_score(
                y_test,
                predictions,
            )
        ),
        "baseline_accuracy": float(
            accuracy_score(
                y_test,
                baseline_predictions,
            )
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "probability_positive_5d": probability,
        "observation_count": len(df),
        "test_observation_count": len(y_test),
    }


def backtest_sma(
    prices: pd.DataFrame,
    fast: int = 20,
    slow: int = 50,
    fee: float = 0.001,
) -> dict:
    df = (
        prices.copy()
        .sort_values("date")
    )

    df["fast"] = (
        df["close"]
        .rolling(fast)
        .mean()
    )

    df["slow"] = (
        df["close"]
        .rolling(slow)
        .mean()
    )

    df["signal"] = (
        df["fast"] > df["slow"]
    ).astype(int)

    df["market_return"] = (
        df["close"]
        .pct_change()
        .fillna(0)
    )

    turnover = (
        df["signal"]
        .diff()
        .abs()
        .fillna(0)
    )

    df["strategy_return"] = (
        df["signal"]
        .shift(1)
        .fillna(0)
        * df["market_return"]
        - turnover * fee
    )

    curve = (
        1 + df["strategy_return"]
    ).cumprod()

    drawdown = (
        curve / curve.cummax()
    ) - 1

    returns = df["strategy_return"]

    sharpe_ratio = (
        float(
            returns.mean()
            / returns.std()
            * np.sqrt(252)
        )
        if returns.std()
        else 0.0
    )

    return {
        "strategy_return": float(
            curve.iloc[-1] - 1
        ),
        "buy_hold_return": float(
            (
                1 + df["market_return"]
            ).prod()
            - 1
        ),
        "sharpe_ratio": sharpe_ratio,
        "maximum_drawdown": float(
            drawdown.min()
        ),
        "trades": int(
            turnover.sum()
        ),
        "history": df[
            [
                "date",
                "close",
                "signal",
                "strategy_return",
            ]
        ].to_dict(
            orient="records"
        ),
    }


def portfolio_metrics(
    price_map: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> dict:
    returns = pd.concat(
        {
            symbol: frame
            .set_index("date")["close"]
            .pct_change()
            for symbol, frame in price_map.items()
        },
        axis=1,
    ).dropna()

    if returns.empty:
        return {}

    weight_vector = np.array(
        [
            weights.get(symbol, 0)
            for symbol in returns.columns
        ]
    )

    portfolio_returns = (
        returns @ weight_vector
    )

    curve = (
        1 + portfolio_returns
    ).cumprod()

    drawdown = (
        curve / curve.cummax()
    ) - 1

    sharpe_ratio = (
        float(
            portfolio_returns.mean()
            / portfolio_returns.std()
            * np.sqrt(252)
        )
        if portfolio_returns.std()
        else 0.0
    )

    return {
        "annualized_return": float(
            curve.iloc[-1]
            ** (252 / len(portfolio_returns))
            - 1
        ),
        "annualized_volatility": float(
            portfolio_returns.std()
            * np.sqrt(252)
        ),
        "sharpe_ratio": sharpe_ratio,
        "maximum_drawdown": float(
            drawdown.min()
        ),
        "correlation": (
            returns.corr()
            .round(4)
            .to_dict()
        ),
    }