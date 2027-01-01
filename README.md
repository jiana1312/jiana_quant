# jiana_quant

A local market site built on [gs_quant](https://github.com/goldmansachs/gs-quant).

- **Index board:** S&P 500, Nasdaq, Dow, Russell 2000 and VIX, with intraday sparklines.
- **Watchlist:** add or remove tickers; saved in your browser.
- **Detail view:** daily price with 50-day moving average, 22-day realised volatility, max drawdown and range returns, all calculated with `gs_quant.timeseries`. Includes headlines.
- **Self-tuning strategy:** a moving-average crossover that re-tunes itself each quarter on the past year (walk-forward), keeps its setting unless a challenger is clearly better, and is scored only on quarters it never trained on, against buy and hold. Logic in `strategy.py`; run `python strategy.py` for its no-lookahead self-check.
- **Success-rate test:** `python evaluate.py` runs the strategy on 60 large US stocks and ETFs and reports how often it beats its own buy and hold and the S&P 500 (SPY). Per-ticker results go to `results.csv`.
- **Realistic strategy comparison:** `python market.py` backtests 9 portfolio strategies as one account each: dividend-adjusted prices, monthly rebalancing, 10 bps per trade, cash earning the T-bill rate, parameters fixed in advance. Results in `market_results.csv`, equity curves in `market_equity.csv`.
- **Sectors and movers:** S&P 500 sector ETFs and the day's top gainers, losers and most active stocks.
- **Backend activity:** a live log of every step the server runs.

Prices come from Yahoo Finance's public endpoints. The Goldman Sachs session is simulated: no Marquee credentials are used, so GS-only pricing and datasets are not available.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Then open http://localhost:8000.

## RD-Agent and algorithms

- `ALGORITHMS.md` documents every algorithm here with exact rules and results.
- `to_qlib.py` writes our US data in Qlib format for Microsoft RD-Agent; `rdagent/us_baseline.yaml` is RD-Agent's baseline adapted to it, with results in `rdagent/us_baseline_results.txt`.

## Tests

With the server running (`.venv/bin/python app.py`):

```bash
.venv/bin/python strategy.py              # strategy never uses future prices
.venv/bin/python tests/test_api.py        # every endpoint, bad input, strict JSON
.venv/bin/python tests/test_accuracy.py   # prices vs Nasdaq, analytics and simulator vs independent maths
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python tests/test_browser.py    # clicks through the site in Chrome, desktop and mobile
```

`session.py` opens a real `GsSession` once you set `GS_CLIENT_ID` and `GS_CLIENT_SECRET`.
