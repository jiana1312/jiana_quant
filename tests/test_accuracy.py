"""Accuracy checks: prices against a second source, analytics against independent recomputation,
and the backtest simulator against a separate vectorised implementation.
Start `.venv/bin/python app.py`, then run `.venv/bin/python tests/test_accuracy.py`."""
import json
import os
import sys
import urllib.request
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import fetch  # noqa: E402
import market  # noqa: E402

failures = []


def check(name, cond, detail=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  ({detail})' if detail else ''))
    cond or failures.append(name)


def yahoo_close(t):
    d, _ = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=1y&interval=1d', 0)
    r = d['chart']['result'][0]
    return pd.Series(r['indicators']['quote'][0]['close'], index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna()


def nasdaq_close(t, cls):
    end, start = date.today(), date.today() - timedelta(days=366)
    u = f'https://api.nasdaq.com/api/quote/{t}/historical?assetclass={cls}&fromdate={start}&todate={end}&limit=400'
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    rows = json.load(urllib.request.urlopen(req, timeout=20))['data']['tradesTable']['rows']
    return pd.Series({pd.Timestamp(pd.to_datetime(x['date'])): float(x['close'].replace('$', '').replace(',', '')) for x in rows})


# 1. Prices: Yahoo vs Nasdaq, one year of daily closes
for t, cls in [('AAPL', 'stocks'), ('MSFT', 'stocks'), ('NVDA', 'stocks'), ('JPM', 'stocks'), ('SPY', 'etf'), ('XLK', 'etf')]:
    try:
        j = pd.concat([yahoo_close(t), nasdaq_close(t, cls)], axis=1, keys=['y', 'n'], sort=True).dropna()
        diff = (j.y / j.n - 1).abs()
        off = int((diff > 0.0005).sum())
        # allow 1 stray day (seen on SPY 2026-04-20: sources use different closing prints)
        check(f'price {t} matches Nasdaq', len(j) > 200 and off <= 1, f'{len(j)} days, {off} off by >0.05%, max {diff.max() * 100:.3f}%')
    except Exception as e:
        print(f'SKIP price {t}: Nasdaq unavailable ({e})')

# 2. Analytics: server vs plain pandas
srv = json.load(urllib.request.urlopen('http://localhost:8000/api/stock?ticker=MSFT&range=2y', timeout=60))
s = pd.Series(srv['close'], index=pd.to_datetime(srv['dates']))
vol = s.pct_change().rolling(22).std() * np.sqrt(252) * 100   # gs_quant: simple returns, sample std, annualised
ma = s.rolling(50).mean()
sv, sm = pd.Series(srv['vol22'], index=s.index, dtype=float), pd.Series(srv['ma50'], index=s.index, dtype=float)
check('volatility series matches', ((sv - vol).abs().max() < 0.01) and sv.isna().equals(vol.isna()),
      f'max diff {(sv - vol).abs().max():.5f}, same missing days {sv.isna().equals(vol.isna())}')
both = sm.notna() & ma.notna()
# gs_quant's ramp starts the line one day after pandas' first full window; it must never start earlier (partial window)
check('moving average series matches', (sm[both] - ma[both]).abs().max() < 1e-6 and sm.first_valid_index() >= ma.first_valid_index(),
      f'max diff {(sm[both] - ma[both]).abs().max():.2e}, first value {sm.first_valid_index().date()}')
st = srv['stats']
# server stats use unrounded prices, the payload is rounded to 4 dp: allow 0.0001 percentage points
check('max drawdown matches', abs(st['max_drawdown_pct'] - (s / s.cummax() - 1).min() * 100) < 1e-4)
check('range return matches', abs(st['period_return_pct'] - (s.iloc[-1] / s.iloc[0] - 1) * 100) < 1e-4)

# 3. Backtest simulator vs an independent vectorised version (SPY trend filter: cash interest + costs)
px, cash = market.load()
sim, _ = market.run(px, cash, market.trend_spy)
p = px['SPY']
me = p.index.to_series().groupby(p.index.to_period('M')).transform('max') == p.index
sig = pd.Series(np.nan, index=p.index)
for i in np.where(me.to_numpy() & (np.arange(len(p)) >= market.WARMUP))[0]:
    sig.iloc[i] = float(p.iloc[i] > p.iloc[i - 199:i + 1].mean())
w = sig.ffill().shift(1).fillna(0)                     # decided at the close, held from the next day
r = p.pct_change().fillna(0)
w_eff = w.copy()                                       # long-only 0/1 switches: no drift between rebalances
daily = w_eff * r + (1 - w_eff) * cash - (w_eff.diff().abs().fillna(0)) * market.COST
eq = (1 + daily).cumprod().loc[sim.index[0]:]
eq = eq / eq.iloc[0]
gap = abs(sim.iloc[-1] / eq.iloc[-1] - 1)
check('simulator matches independent trend-filter backtest', gap < 0.005, f'final {sim.iloc[-1]:.4f} vs {eq.iloc[-1]:.4f}, gap {gap * 100:.3f}%')

print(f'\n{len(failures)} failure(s)' + (': ' + ', '.join(failures) if failures else ''))
sys.exit(1 if failures else 0)
