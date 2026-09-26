# EquityLens

EquityLens is an educational stock analytics platform. It downloads historical market data when available, stores it locally, computes risk and technical indicators, trains a simple time-ordered direction model, backtests a moving-average strategy, and compares portfolio risk.

It is not investment advice and does not guarantee returns.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env           # Windows: copy .env.example .env
streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

## Run the API

```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## API endpoints

- `GET /health`
- `GET /stocks/{symbol}/metrics`
- `GET /stocks/{symbol}/prediction`
- `POST /backtest`

Example:

```bash
curl http://127.0.0.1:8000/stocks/AAPL/metrics
curl http://127.0.0.1:8000/stocks/AAPL/prediction
```

## Docker

```bash
docker compose up --build
```

Open `http://localhost:8501`.

## Next improvements

1. Add Alembic migrations.
2. Add a PostgreSQL service and replace the SQLite URL.
3. Add authentication and saved portfolios.
4. Add news sentiment with a clearly documented data source.
5. Add XGBoost and walk-forward validation.
6. Add tests for indicators, metrics, and backtesting.
7. Add CI with GitHub Actions.

