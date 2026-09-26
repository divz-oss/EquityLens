from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from analytics import backtest_sma, risk_metrics, train_direction_model
from data_service import load_prices

app = FastAPI(title="EquityLens API", version="1.0.0", description="Educational stock analytics and backtesting API")


class BacktestRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    fast_window: int = Field(default=20, ge=2, le=200)
    slow_window: int = Field(default=50, ge=3, le=300)
    transaction_fee: float = Field(default=0.001, ge=0, le=0.1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "equitylens-api"}


@app.get("/stocks/{symbol}/metrics")
def stock_metrics(symbol: str) -> dict:
    prices = load_prices(symbol.upper())
    if prices.empty:
        raise HTTPException(status_code=404, detail="No price data found")
    return {"symbol": symbol.upper(), "metrics": risk_metrics(prices)}


@app.get("/stocks/{symbol}/prediction")
def stock_prediction(symbol: str) -> dict:
    prices = load_prices(symbol.upper())
    return {"symbol": symbol.upper(), "prediction": train_direction_model(prices)}


@app.post("/backtest")
def backtest(request: BacktestRequest) -> dict:
    if request.fast_window >= request.slow_window:
        raise HTTPException(status_code=422, detail="fast_window must be smaller than slow_window")
    prices = load_prices(request.symbol.upper())
    result = backtest_sma(prices, request.fast_window, request.slow_window, request.transaction_fee)
    result.pop("history", None)
    return {"symbol": request.symbol.upper(), "parameters": request.model_dump(), "result": result}

