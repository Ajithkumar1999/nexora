# NIFTY 50 Intraday AI Algo Trading System

5-minute price-action trading platform for **NIFTY 50 only**. It combines
deterministic strategies, a final-veto risk engine, backtesting, real-market-data
paper trading, and strictly gated live execution.

> Live trading is disabled by default. This project never simulates broker
> authentication, market data, or order success.

## Pages

| Page | Purpose |
| --- | --- |
| Overview | Market context, indicators, regime and session guidance |
| Backtest | 1M / 3M / 6M / 1Y / custom historical tests |
| Paper Trading | Real broker data with simulated orders — no real money |
| Live Trading | Protected live mode with explicit activation and kill switch |
| **Broker Connections** | **API credentials, OAuth, status, test connection, disconnect** |
| Trade Journal | Backtest and execution trade history |
| Strategy Configuration | YAML-driven strategy parameters |
| Risk Management | YAML-driven capital, loss and exposure limits |
| AI Insights | Advisory-only agent analysis |
| Strategy Comparison | Real completed-run comparison by period, setup and tested settings |

### Where do I enter broker API details?

Sidebar **Navigation → Broker Connections → API configuration**. The expander
contains API key, API secret, redirect URI and client ID fields. Secrets are
masked, encrypted at rest and never read back into the UI. If no encryption key
exists yet, click **Generate local encryption key** first.

## Local setup

```powershell
cd D:\nexora
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python -m streamlit run dashboard\app.py
```

Open <http://localhost:8501>. Select **Demo Data** in the sidebar to load the
clearly labeled synthetic dataset in `datasets/nifty_demo_5m.csv`.

### Local daily history CSV

`NIFTY 50-28-11-2025-to-28-11-2026.csv` contains **247 daily bars**
(28-Nov-2025 → 27-Nov-2026). Enable **Use local daily CSV as context** in the
sidebar to show daily EMA trend, ATR, period high/low and a daily chart on the
Overview page.

This data is **context only**. Daily OHLC cannot produce real 5-minute candles,
VWAP or intraday signals, so it is never used for entries, backtests or paper
execution. Those still require 5m/15m/1h candles from the connected broker.

## Backtest workflow

The **Backtest** page never displays sample or projected performance. Every
KPI, chart, comparison row and trade row is computed by `BacktestEngine` from
completed trades for the selected date range.

1. Load 5-minute NIFTY data (real yfinance feed or the clearly labeled demo
   dataset), then open **Backtest**.
2. Choose `1 Month`, `3 Months`, `6 Months`, `1 Year` or `Custom Date Range`;
   set capital, lots, lot size, strategy, direction, costs, slippage, stops,
   targets, minimum R:R and AI score filter. Presets are anchored to the latest
   real candle; custom ranges are clamped to real data.
3. Click **Run Backtest** for a fresh, uniquely identified run, or
   **Run All Periods** to run independent backtests for the four presets with
   the same settings.
4. Review the KPI cards, nine interactive Plotly analytics charts, the
   trade-by-trade table (with CSV export) and the period comparison table.
5. Open, compare, delete or re-run saved runs under **Previous backtests**.

Total quantity is `lots × lot size` (for example `3 × 65 = 195`). Gross P&L,
costs, equity, drawdown, monthly P&L and all amount-based averages scale with
that quantity; trade selection and win rate do not. With fixed lots, the
per-trade sizing heuristic is informational — hard limits (daily loss, trade
count, consecutive losses, minimum R:R and trading hours) still apply.

## Configuration

- `config/backtest.yaml` — Backtest page defaults, preset lots, cost and fill settings
- `config/strategy.yaml` — timeframes, trading window, setups, stops, targets
- `config/risk.yaml` — capital, risk per trade, daily loss, trade limits, costs
- `config/broker.yaml` — broker adapter settings and paper fill behavior
- `.env` (never committed) — encryption key and the live-trading flag

All strategy and risk parameters come from YAML; there are no hardcoded trading
parameters in the UI.

## Credential security

- Fernet (AES-128-CBC + HMAC-SHA256) encryption at rest.
- Key from `NEXORA_ENCRYPTION_KEY` or a key file outside the credential vault.
- Fail closed when the key is missing or corrupt; no plaintext fallback.
- Secrets are never logged, returned to the frontend, or stored in Git.
- `.env`, `.streamlit/secrets.toml`, `*.key`, `*.pem`, `*.enc`, `.nexora/` and
  `.vault/` are excluded by `.gitignore`.

## Live trading gates

Live mode remains blocked until **all** of the following pass:

1. `NEXORA_LIVE_TRADING_ENABLED=1` (or the equivalent Streamlit secret)
2. Verified broker connection (`CONNECTED`, not merely configured)
3. Real market data and expected permissions confirmed by **Test connection**
4. Paper trading validated
5. Risk engine, reconciliation and protective-stop checks pass
6. Explicit in-app activation on the **Live Trading** page

`STOP LIVE TRADING` disables new entries and cancels pending entry orders while
preserving broker-held protective exits. Closing open positions is a separate,
confirmed action that places real market exit orders.

## Streamlit Community Cloud deployment

1. Push this repository to GitHub (public, or grant your Streamlit account
   access to a private repo).
2. In Streamlit Cloud, create an app with:
   - **Repository**: your repository
   - **Branch**: `main`
   - **Main file path**: `dashboard/app.py`
3. In **App settings → Secrets**, add only non-secret defaults if needed, e.g.

   ```toml
   NEXORA_LIVE_TRADING_ENABLED = "0"
   ```

   For broker connections on Cloud, also set a Fernet `NEXORA_ENCRYPTION_KEY`.
   Never paste API secrets into the repository.
4. Deploy. Select **Demo Data** in the sidebar if real data is unavailable.

## Tests

```powershell
python -m pytest -q
```

The suite covers encryption, auth expiry/failure, rate limits, disconnects,
paper execution, live validation, duplicate prevention, partial fills,
reconciliation, kill switch, mode isolation, VWAP session resets, backtest
runtime behavior, lot-based P&L, Indian costs, metrics, period boundaries,
real period comparison, the Backtest UI workflow and every Streamlit page.
