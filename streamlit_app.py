from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    add_features,
    backtest_sma,
    portfolio_metrics,
    risk_metrics,
    train_direction_model,
)

from data_service import (
    load_prices_with_source,
    normalize_symbol,
)


st.set_page_config(
    page_title="EquityLens",
    page_icon="📈",
    layout="wide",
)


st.title("📈 EquityLens")

st.caption(
    "Educational stock research, risk analysis, "
    "and backtesting dashboard — not investment advice."
)


with st.sidebar:
    st.header("Controls")

    entered_symbol = st.text_input(
        "Stock symbol",
        "AAPL",
    )


try:
    symbol = normalize_symbol(
        entered_symbol
    )

except ValueError as error:
    st.error(str(error))
    st.stop()


prices, data_source = load_prices_with_source(
    symbol
)


if data_source == "yahoo_finance":
    st.success(
        "Data source: Yahoo Finance"
    )

elif data_source == "database":
    st.info(
        "Data source: local database cache"
    )

else:
    st.warning(
        "Data source: demo data. "
        "Live market data was unavailable."
    )


features = add_features(prices)
metrics = risk_metrics(prices)


st.subheader(f"{symbol} overview")


columns = st.columns(5)


cards = [
    (
        "Latest price",
        metrics.get("latest_price", 0),
        "%.2f",
    ),
    (
        "Total return",
        metrics.get("total_return", 0),
        "%.2f%%",
    ),
    (
        "Annual volatility",
        metrics.get(
            "annualized_volatility",
            0,
        ),
        "%.2f%%",
    ),
    (
        "Sharpe ratio",
        metrics.get(
            "sharpe_ratio",
            0,
        ),
        "%.2f",
    ),
    (
        "Max drawdown",
        metrics.get(
            "maximum_drawdown",
            0,
        ),
        "%.2f%%",
    ),
]


for column, (
    label,
    value,
    number_format,
) in zip(columns, cards):
    if "%%" in number_format:
        column.metric(
            label,
            number_format % (value * 100),
        )
    else:
        column.metric(
            label,
            number_format % value,
        )


figure = go.Figure()


figure.add_trace(
    go.Candlestick(
        x=features["date"],
        open=features["open"],
        high=features["high"],
        low=features["low"],
        close=features["close"],
        name="Price",
    )
)


figure.add_trace(
    go.Scatter(
        x=features["date"],
        y=features["sma_20"],
        name="SMA 20",
        line={"width": 1},
    )
)


figure.add_trace(
    go.Scatter(
        x=features["date"],
        y=features["sma_50"],
        name="SMA 50",
        line={"width": 1},
    )
)


figure.update_layout(
    height=520,
    xaxis_rangeslider_visible=False,
)


st.plotly_chart(
    figure,
    use_container_width=True,
)


left_column, right_column = st.columns(2)


with left_column:
    st.subheader("Technical indicators")

    st.line_chart(
        features.set_index("date")[
            [
                "rsi_14",
                "volatility_20",
            ]
        ].dropna()
    )


with right_column:
    st.subheader("Direction model")

    prediction = train_direction_model(
        prices
    )

    if "error" in prediction:
        st.warning(
            prediction["error"]
        )

    else:
        st.metric(
            "Probability of positive 5-day return",
            f"{prediction['probability_positive_5d']:.1%}",
        )

        model_columns = st.columns(4)

        model_columns[0].metric(
            "Test accuracy",
            f"{prediction['test_accuracy']:.1%}",
        )

        model_columns[1].metric(
            "Baseline accuracy",
            f"{prediction['baseline_accuracy']:.1%}",
        )

        model_columns[2].metric(
            "Precision",
            f"{prediction['precision']:.1%}",
        )

        model_columns[3].metric(
            "Recall",
            f"{prediction['recall']:.1%}",
        )

        st.caption(
            f"F1-score: "
            f"{prediction['f1_score']:.1%} | "
            f"Test observations: "
            f"{prediction['test_observation_count']}"
        )

        st.caption(
            "The model uses time-ordered historical data. "
            "These metrics do not imply future performance."
        )


st.subheader(
    "Moving-average strategy backtest"
)


fast_column, slow_column, fee_column = (
    st.columns(3)
)


fast_window = fast_column.number_input(
    "Fast window",
    2,
    100,
    20,
)


slow_window = slow_column.number_input(
    "Slow window",
    3,
    200,
    50,
)


transaction_fee = fee_column.number_input(
    "Transaction fee",
    0.0,
    0.05,
    0.001,
    format="%.4f",
)


if fast_window >= slow_window:
    st.error(
        "Fast window must be smaller "
        "than slow window."
    )

else:
    result = backtest_sma(
        prices,
        fast_window,
        slow_window,
        transaction_fee,
    )

    backtest_columns = st.columns(4)

    backtest_columns[0].metric(
        "Strategy return",
        f"{result['strategy_return']:.1%}",
    )

    backtest_columns[1].metric(
        "Buy & hold",
        f"{result['buy_hold_return']:.1%}",
    )

    backtest_columns[2].metric(
        "Strategy Sharpe",
        f"{result['sharpe_ratio']:.2f}",
    )

    backtest_columns[3].metric(
        "Max drawdown",
        f"{result['maximum_drawdown']:.1%}",
    )

    history = pd.DataFrame(
        result["history"]
    )

    st.line_chart(
        history.set_index("date")[
            ["strategy_return"]
        ].cumsum()
    )


st.subheader(
    "Portfolio risk comparison"
)


portfolio_symbols = (
    st.text_input(
        "Portfolio symbols, comma-separated",
        f"{symbol},MSFT,GOOGL",
    )
    .upper()
    .replace(" ", "")
    .split(",")
)


weights_input = st.text_input(
    "Weights, comma-separated",
    "0.4,0.3,0.3",
)


try:
    weights_values = [
        float(value)
        for value in weights_input.split(",")
    ]

    weights_are_valid = (
        len(portfolio_symbols)
        == len(weights_values)
        and abs(
            sum(weights_values) - 1
        ) < 0.01
    )

    if weights_are_valid:
        try:
            price_map = {
                item: load_prices_with_source(
                    item
                )[0]
                for item in portfolio_symbols
            }

            portfolio = portfolio_metrics(
                price_map,
                dict(
                    zip(
                        portfolio_symbols,
                        weights_values,
                    )
                ),
            )

            portfolio_columns = st.columns(4)

            portfolio_columns[0].metric(
                "Annual return",
                f"{portfolio['annualized_return']:.1%}",
            )

            portfolio_columns[1].metric(
                "Annual volatility",
                f"{portfolio['annualized_volatility']:.1%}",
            )

            portfolio_columns[2].metric(
                "Sharpe ratio",
                f"{portfolio['sharpe_ratio']:.2f}",
            )

            portfolio_columns[3].metric(
                "Max drawdown",
                f"{portfolio['maximum_drawdown']:.1%}",
            )

            st.subheader("Correlation matrix")

            correlation_table = pd.DataFrame(
                portfolio["correlation"]
            )

            st.dataframe(
                correlation_table,
                use_container_width=True,
            )

        except ValueError as error:
            st.warning(
                f"Portfolio input error: {error}"
            )

    else:
        st.info(
            "Enter one weight per symbol and "
            "make the weights sum to 1.0."
        )

except ValueError:
    st.warning(
        "Weights must be numeric, for example: "
        "0.4,0.3,0.3"
    )