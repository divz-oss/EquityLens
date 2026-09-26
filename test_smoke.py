import pandas as pd

from analytics import add_features, backtest_sma, risk_metrics, train_direction_model
from data_service import demo_prices


def test_analytics_smoke():
    prices = demo_prices("TEST", 260)
    features = add_features(prices)
    assert len(features) == 260
    assert "rsi_14" in features.columns
    assert risk_metrics(prices)["latest_price"] > 0
    assert backtest_sma(prices)["trades"] >= 0
    assert "test_accuracy" in train_direction_model(prices)

