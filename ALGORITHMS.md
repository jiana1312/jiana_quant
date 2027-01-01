# Algorithms

Every algorithm in this project: the exact rules, where the code is, what it scored on real data, and its limits.
Data is Yahoo Finance daily bars unless stated. Results are from runs on 2026-12-30 to 2027-01-01.

**Bottom line:** on fair, survivorship-free tests, nothing here beat simply holding the S&P 500 (SPY).
None of it is investment advice, and none of it is a Goldman Sachs trading algorithm: those are not public.
gs_quant is Goldman's public analytics library; here it supplies the time-series maths.

---

## 1. Dashboard analytics

Code: `app.py` (`analyse`), shown on the detail chart at http://localhost:8000.

| Measure | Definition |
|---|---|
| 22-day volatility | `gs_quant.timeseries.volatility(close, Window(22, 22))`: sample standard deviation of the last 22 **simple** daily returns × √252, in %. No value until 22 returns exist. |
| 50-day moving average | `moving_average(close, Window(50, 50))`: mean of the last 50 closes. No value until 50 closes exist. |
| Max drawdown | `max_drawdown(close)`: worst fall from a running peak over the range shown. |
| Range return | last close ÷ first close − 1. |

Verified in `tests/test_accuracy.py` against plain pandas (match to 0.0001) and prices against Nasdaq (match except one SPY day, 2026-04-20, off 0.2%).

## 2. Self-tuning moving-average crossover

Code: `strategy.py` (`walk_forward`), panel "Self-tuning strategy" on the site.

**Signal.** Long when the fast simple moving average of the close is above the slow one at yesterday's close, otherwise flat (no shorting, cash earns nothing).

**Candidates.** Fast ∈ {5, 10, 20, 30, 50} days, slow ∈ {50, 100, 150, 200} days, fast < slow: 18 settings.

**Walk-forward self-tuning, every quarter (63 trading days):**
1. Score all 18 settings by annualised Sharpe ratio over the previous year (252 days), costs included.
2. Keep the current setting (the champion) unless the best challenger beats it by more than **0.10 Sharpe**. This margin stops it jumping between near-equal settings.
3. Trade the chosen setting for the next quarter, which it has never seen.
4. Only these unseen quarters count in the results. The first 200 days are warm-up for the 200-day average.

**Costs.** 5 bps per position change, charged on the stitched path so switches between settings cost too.

**Check.** `python strategy.py` changes the last price of a synthetic series and asserts no earlier result moves (no lookahead).

**Result** (`evaluate.py`, 60 large US stocks and ETFs, about 8.2 unseen years each, `results.csv`):

| Strategy beats… | Rate |
|---|---|
| Its own buy and hold, annual return | 4 / 60 (7%) |
| Its own buy and hold, Sharpe | 8 / 60 (13%) |
| Its own buy and hold, max drawdown | 41 / 60 (68%) |
| SPY, annual return | 11 / 60 (18%) |

Median cost: about 8 points of annual return against holding the same stock. It reduces crashes but misses rebounds, and the rebounds were worth more.

## 3. Realistic portfolio backtest

Code: `market.py`. Output: `market_results.csv`, `market_equity.csv`.

**Market rules:**
- One account per strategy, starting at $1, from 2018-01-31 (first trade) to 2026-12-30.
- Dividend-adjusted prices. Rebalanced at each month-end close, using only data up to that close.
- Positions drift with prices between rebalances.
- 10 bps cost per dollar traded.
- Uninvested cash earns the 13-week T-bill rate (^IRX).
- All parameters are textbook defaults fixed before testing, not tuned.

**Strategies:**

| Strategy | Rule at each month end |
|---|---|
| S&P 500 buy and hold | 100% SPY |
| Equal weight, 11 sectors | 1/11 in each S&P sector ETF |
| Sector momentum, top 3 | the 3 sector ETFs with the best return from 12 months ago to 1 month ago, equal weight |
| SPY with 200-day trend filter | 100% SPY if SPY is above its 200-day average, else 100% cash |
| SPY with 15% volatility target | SPY weight = min(1, 15% ÷ SPY's 63-day annualised volatility), rest in cash |
| Equal weight, all stocks | 1/50 in each of 50 large US stocks |
| Momentum, top 10 | the 10 stocks with the best 12-minus-1-month return, equal weight |
| Momentum, top 10, with trend filter | as above, but all cash when SPY is below its 200-day average |
| Low volatility, top 10 | the 10 stocks with the lowest 1-year daily volatility, equal weight |

**Results:**

| Strategy | Annual return | Sharpe | Max drawdown | Beats SPY over 1 year |
|---|---|---|---|---|
| *Survivorship-free* | | | | |
| S&P 500 buy and hold | 13.0% | 0.59 | −33.7% | — |
| Sector momentum, top 3 | 12.5% | 0.57 | −31.5% | 28% |
| Equal weight, 11 sectors | 11.2% | 0.54 | −36.2% | 30% |
| SPY with 15% volatility target | 9.8% | 0.49 | −32.2% | 28% |
| SPY with 200-day trend filter | 6.3% | 0.32 | −24.5% | 7% |
| *Biased: picks from today's 50 large caps* | | | | |
| Momentum, top 10 | 21.9% | 0.78 | −33.1% | 72% |
| Equal weight, all stocks | 17.9% | 0.80 | −34.2% | 85% |
| Low volatility, top 10 | 11.5% | 0.61 | −26.6% | 38% |
| Momentum, top 10, with trend filter | 9.5% | 0.41 | −29.1% | 36% |

The stock rows look good because the 50 stocks were chosen in 2026 as today's biggest companies: blindly holding all of them beat SPY 85% of the time. That is hindsight, not skill.

**Checks.** The simulator's SPY account matches SPY's own price path (asserted on every run), and `tests/test_accuracy.py` matches the trend-filter account against a separately written vectorised backtest to 0.006%.

## 4. RD-Agent baseline (Microsoft RD-Agent + Qlib)

Code: `to_qlib.py` (US data → Qlib format), `rdagent/us_baseline.yaml` (config), `rdagent/us_baseline_results.txt`.
RD-Agent runs in Docker (`rdagent-env`); backtests run in its built-in Qlib environment, no Docker access needed.

**Model.** RD-Agent's own baseline, unchanged:
- **Features:** 20 price and volume factors (ALPHA20): R² of the close over 5, 10, 20 and 60 days; close/volume correlations; 5- and 10-day regression residuals; volatility-weighted volume; 60-day rate of change; candle shape (KLEN, KLOW); 5-day volatility.
- **Target:** the return from tomorrow's close to the next day's close.
- **Processing:** features robust-z-scored, then the label z-scored across stocks each day.
- **Model:** LightGBM (learning rate 0.2, max depth 8, 210 leaves, strong L1/L2 regularisation).
- **Trading:** each day, hold the top-k stocks by predicted return and swap out up to n of the worst held each day (TopkDropout).

| | China CSI 300 (built-in data) | US, our 50 stocks |
|---|---|---|
| Train / valid / test | 2008–14 / 2015–16 / 2017-01 to 2020-07 | 2017–21 / 2022 / 2023-01 to 2026-12 |
| Holdings | top 50, swap 5 a day | top 10, swap 2 a day |
| Costs | 0.05% buy, 0.15% sell | 0.10% each way |
| Benchmark | CSI 300 index | SPY |
| Prediction quality (IC) | 0.031 | **−0.001 (none)** |
| Excess return vs benchmark, before costs | +8.6% a year | −0.4% a year |
| Excess return vs benchmark, after costs | +4.1% a year | **−9.4% a year** |
| Information ratio after costs | 0.46 | −0.80 |

On US large caps the baseline has no predictive power, and trading daily turns that into a large loss after costs.
The Chinese result is a modest, real-looking edge in a less efficient market, on community data ending in 2020.
Qlib reports annualised return as mean daily return × 252, not compounded.

An RD-Agent AI research loop (`fin_factor`, 1 loop, 50-minute cap) was also started on 2026-12-31. It generated a hypothesis (short-term momentum and volatility factors) but hit the time cap before coding or testing anything, so there is no result.

## 5. What works best

1. **For return:** a low-cost S&P 500 index fund. It won every fair comparison and barely trades.
2. **For smaller crashes:** trend filters and volatility targeting cut the worst drop (−25% to −32% against −34%) but cost 3 to 7 points of annual return.
3. **Nothing here is evidence of an edge.** Differences of a few tenths of Sharpe over 9 years are within noise. The biased stock strategies and the Chinese-market RD-Agent result need survivorship-free, longer, out-of-sample testing before anyone should believe them.

## Reproduce

```bash
.venv/bin/python strategy.py      # self-check
.venv/bin/python evaluate.py      # section 2 result
.venv/bin/python market.py        # section 3 result
.venv/bin/python to_qlib.py       # section 4 data
W="$HOME/rd-agent/work"; mkdir -p "$W/us_baseline" && cp rdagent/us_baseline.yaml "$W/us_baseline/"
docker run --rm -e HOME="$W" -v "$W:$W" -w "$W/us_baseline" \
  rdagent-env /opt/conda/envs/rdagent4qlib/bin/qrun us_baseline.yaml
```
