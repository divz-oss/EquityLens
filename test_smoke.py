import pytest

from analytics import (
    add_features,
    backtest_sma,
    risk_metrics,
    train_direction_model,
)

from data_service import (
    demo_prices,
    normalize_symbol,
)


def test_symbol_is_normalized_and_validated():
    assert normalize_symbol(
        "  aapl  "
    ) == "AAPL"

    with pytest.raises(ValueError):
        normalize_symbol(
            "AAPL/INVALID"
        )


def test_demo_prices_have_expected_columns():
    prices = demo_prices(
        "TEST",
        10,
    )

    assert len(prices) == 10

    assert list(prices.columns) == [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    assert prices["symbol"].eq(
        "TEST"
    ).all()


def test_analytics_smoke():
    prices = demo_prices(
        "TEST",
        260,
    )

    features = add_features(prices)

    assert len(features) == 260

    assert "rsi_14" in features.columns

    assert features["target"].tail(
        5
    ).isna().all()

    assert risk_metrics(prices)[
        "latest_price"
    ] > 0

    assert backtest_sma(prices)[
        "trades"
    ] >= 0

    prediction = train_direction_model(
        prices
    )

    assert "test_accuracy" in prediction

    assert "baseline_accuracy" in prediction

    assert "precision" in prediction

    assert "recall" in prediction

    assert "f1_score" in prediction

    assert (
        "probability_positive_5d"
        in prediction
    )