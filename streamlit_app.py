from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import add_features, backtest_sma, portfolio_metrics, risk_metrics, train_direction_model
from data_service import load_prices

st.set_page_config(page_title="EquityLens", page_icon="📈", layout="wide")
st.title("📈 EquityLens")
st.caption("Educational stock research, risk analysis, and backtesting dashboard — not investment advice.")

with st.sidebar:
    st.header("Controls")
    symbol = st.text_input("Stock symbol", "AAPL").upper().strip()
    period_note = st.info("The app uses downloaded data when available and demo data offline.")

prices = load_prices(symbol)
features = add_features(prices)
metrics = risk_metrics(prices)

st.subheader(f"{symbol} overview")
cols = st.columns(5)
cards = [("Latest price", metrics.get("latest_price", 0), "%.2f"), ("Total return", metrics.get("total_return", 0), "%.2f%%"), ("Annual volatility", metrics.get("annualized_volatility", 0), "%.2f%%"), ("Sharpe ratio", metrics.get("sharpe_ratio", 0), "%.2f"), ("Max drawdown", metrics.get("maximum_drawdown", 0), "%.2f%%")]
for col, (label, value, fmt) in zip(cols, cards):
    if "%%" in fmt:
        col.metric(label, fmt % (value * 100))
    else:
        col.metric(label, fmt % value)

fig = go.Figure()
fig.add_trace(go.Candlestick(x=features["date"], open=features["open"], high=features["high"], low=features["low"], close=features["close"], name="Price"))
fig.add_trace(go.Scatter(x=features["date"], y=features["sma_20"], name="SMA 20", line={"width": 1}))
fig.add_trace(go.Scatter(x=features["date"], y=features["sma_50"], name="SMA 50", line={"width": 1}))
fig.update_layout(height=520, xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Technical indicators")
    st.line_chart(features.set_index("date")[["rsi_14", "volatility_20"]].dropna())
with right:
    st.subheader("Direction model")
    prediction = train_direction_model(prices)
    if "error" in prediction:
        st.warning(prediction["error"])
    else:
        st.metric("Probability of positive 5-day return", f"{prediction['probability_positive_5d']:.1%}")
        st.metric("Time-ordered test accuracy", f"{prediction['test_accuracy']:.1%}")
        st.caption("Accuracy is historical and does not imply future performance.")

st.subheader("Moving-average strategy backtest")
fast, slow, fee = st.columns(3)
fast_window = fast.number_input("Fast window", 2, 100, 20)
slow_window = slow.number_input("Slow window", 3, 200, 50)
transaction_fee = fee.number_input("Transaction fee", 0.0, 0.05, 0.001, format="%.4f")
if fast_window >= slow_window:
    st.error("Fast window must be smaller than slow window.")
else:
    result = backtest_sma(prices, fast_window, slow_window, transaction_fee)
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Strategy return", f"{result['strategy_return']:.1%}")
    b2.metric("Buy & hold", f"{result['buy_hold_return']:.1%}")
    b3.metric("Strategy Sharpe", f"{result['sharpe_ratio']:.2f}")
    b4.metric("Max drawdown", f"{result['maximum_drawdown']:.1%}")
    history = pd.DataFrame(result["history"])
    st.line_chart(history.set_index("date")[["strategy_return"]].cumsum())

st.subheader("Portfolio risk comparison")
symbols = st.text_input("Portfolio symbols, comma-separated", f"{symbol},MSFT,GOOGL").upper().replace(" ", "").split(",")
weights_input = st.text_input("Weights, comma-separated", "0.4,0.3,0.3")
try:
    weights_values = [float(value) for value in weights_input.split(",")]
    if len(symbols) == len(weights_values) and abs(sum(weights_values) - 1) < 0.01:
        price_map = {item: load_prices(item) for item in symbols}
        portfolio = portfolio_metrics(price_map, dict(zip(symbols, weights_values)))
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Annual return", f"{portfolio['annualized_return']:.1%}")
        p2.metric("Annual volatility", f"{portfolio['annualized_volatility']:.1%}")
        p3.metric("Sharpe ratio", f"{portfolio['sharpe_ratio']:.2f}")
        p4.metric("Max drawdown", f"{portfolio['maximum_drawdown']:.1%}")
        st.json(portfolio["correlation"])
    else:
        st.info("Enter one weight per symbol and make the weights sum to 1.0.")
except ValueError:
    st.warning("Weights must be numeric, for example: 0.4,0.3,0.3")

