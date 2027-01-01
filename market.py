"""Realistic portfolio backtest: which simple strategy works best?
Run: .venv/bin/python market.py   (writes market_results.csv and market_equity.csv)

Market rules:
  - one account starting at $1, dividend-adjusted prices, rebalanced at each month-end close
  - weights decided with data up to that close only, positions drift with prices between rebalances
  - every dollar traded costs COST (commission + spread + slippage)
  - uninvested cash earns the 13-week T-bill rate (^IRX)
  - all strategy parameters are textbook defaults fixed in advance, not tuned on this data"""
import numpy as np
import pandas as pd
from gs_quant.timeseries import max_drawdown

from app import fetch
from evaluate import UNIVERSE

COST = 0.0010   # 10 bps per dollar traded
WARMUP = 252    # one year of history before the first trade
STOCKS = [t for t in UNIVERSE if t not in ('SPY', 'QQQ', 'IWM', 'DIA') and not t.startswith('XL')]
# all 11 S&P sector ETFs: picked by definition, not by past performance, so no survivorship bias
SECTORS = ['XLK', 'XLF', 'XLV', 'XLE', 'XLY', 'XLP', 'XLI', 'XLU', 'XLB', 'XLRE', 'XLC']


def load():
    def series(t, field):
        d, _ = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=10y&interval=1d', 3600)
        r = d['chart']['result'][0]
        v = r['indicators']['adjclose'][0]['adjclose'] if field == 'adj' else r['indicators']['quote'][0]['close']
        s = pd.Series(v, index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna()
        return s[~s.index.duplicated(keep='last')]
    px = pd.DataFrame({t: series(t, 'adj') for t in STOCKS + SECTORS + ['SPY']}).dropna(how='all')
    px = px.loc[px['SPY'].notna()].ffill()
    cash = (series('^IRX', 'close').reindex(px.index).ffill().bfill() / 100 / 252)
    return px, cash


def run(px, cash, weights_fn):
    """Simulate the account. weights_fn(history) -> target weights (Series, sum <= 1, rest in cash)."""
    rets = px.pct_change().fillna(0).to_numpy()
    month_end = px.index.to_series().groupby(px.index.to_period('M')).transform('max') == px.index
    h, c = np.zeros(px.shape[1]), 1.0     # dollars in each asset, dollars in cash
    values, traded = [], 0.0
    for i in range(len(px)):
        if i:
            h *= 1 + rets[i]
            c *= 1 + cash.iloc[i]
        v = h.sum() + c
        if i >= WARMUP and month_end.iloc[i]:
            w = weights_fn(px.iloc[:i + 1]).reindex(px.columns).fillna(0).to_numpy()
            target = w * v
            trade = np.abs(target - h).sum()
            v -= trade * COST
            traded += trade / v
            h, c = w * v, v * (1 - w.sum())
        values.append(v)
    first = int(np.argmax(month_end.to_numpy() & (np.arange(len(px)) >= WARMUP)))  # clock starts at the first trade
    eq = pd.Series(values, index=px.index).iloc[first:]
    return eq / eq.iloc[0], traded / (len(eq) / 252)


# ---- strategies: each sees only history up to the rebalance close ----
def spy_hold(h):
    return pd.Series({'SPY': 1.0})


def equal_weight(h, names=STOCKS):
    live = h[names].iloc[-1].dropna().index
    return pd.Series(1 / len(live), index=live)


def trend_spy(h):  # Faber 200-day trend filter
    return pd.Series({'SPY': 1.0 if h['SPY'].iloc[-1] > h['SPY'].iloc[-200:].mean() else 0.0})


def vol_target_spy(h, target=0.15):  # scale exposure to 15% annual vol, no leverage
    vol = h['SPY'].pct_change().iloc[-63:].std() * np.sqrt(252)
    return pd.Series({'SPY': min(1.0, target / vol)})


def momentum(h, n=10, names=STOCKS):  # 12-1 month momentum, top n, equal weight
    m = h[names].iloc[-21] / h[names].iloc[-252] - 1
    return pd.Series(1 / n, index=m.dropna().nlargest(n).index)


def momentum_trend(h):
    return momentum(h) if h['SPY'].iloc[-1] > h['SPY'].iloc[-200:].mean() else pd.Series(dtype=float)


def low_vol(h, n=10):  # lowest 1-year volatility, top n, equal weight
    v = h[STOCKS].pct_change().iloc[-252:].std()
    return pd.Series(1 / n, index=v.dropna().nsmallest(n).index)


STRATEGIES = {
    'S&P 500 buy and hold (SPY)': spy_hold,
    'Equal weight, 11 sectors': lambda h: equal_weight(h, SECTORS),
    'Sector momentum, top 3': lambda h: momentum(h, 3, SECTORS),
    'Equal weight, all stocks': equal_weight,
    'SPY with 200-day trend filter': trend_spy,
    'SPY with 15% volatility target': vol_target_spy,
    'Momentum, top 10': momentum,
    'Momentum, top 10, with trend filter': momentum_trend,
    'Low volatility, top 10': low_vol,
}


def stats(eq, cash, spy_eq, turnover):
    r = eq.pct_change().dropna()
    ex = r - cash.reindex(r.index)
    yrs = len(r) / 252
    half = eq.index[len(eq) // 2]
    cagr = lambda e: (e.iloc[-1] / e.iloc[0]) ** (252 / (len(e) - 1)) - 1
    roll = eq.pct_change(252).dropna()
    beat = (roll > spy_eq.pct_change(252).reindex(roll.index) + 1e-6).mean()  # exact ties (fully invested in SPY) are not wins
    return {'CAGR %': cagr(eq) * 100, 'Volatility %': r.std() * np.sqrt(252) * 100,
            'Sharpe': ex.mean() / ex.std() * np.sqrt(252), 'Max drawdown %': max_drawdown(eq).iloc[-1] * 100,
            'First half CAGR %': cagr(eq.loc[:half]) * 100, 'Second half CAGR %': cagr(eq.loc[half:]) * 100,
            'Beats SPY, rolling 1y %': beat * 100, 'Turnover/yr': turnover, 'Years': yrs}


if __name__ == '__main__':
    px, cash = load()
    curves = {name: run(px, cash, fn) for name, fn in STRATEGIES.items()}
    spy_eq = curves['S&P 500 buy and hold (SPY)'][0]
    # self-check: the simulator's SPY hold must track SPY's own adjusted price, less the one-off entry cost
    ref = px['SPY'].iloc[-1] / px['SPY'].loc[spy_eq.index[0]]  # equity is normalised after the entry trade
    assert abs(spy_eq.iloc[-1] / ref - 1) < 1e-3, f'simulator drift: {spy_eq.iloc[-1]} vs {ref}'
    table = pd.DataFrame({k: stats(eq, cash, spy_eq, to) for k, (eq, to) in curves.items()}).T
    table = table.sort_values('Sharpe', ascending=False).round(2)
    table.to_csv('market_results.csv')
    pd.DataFrame({k: v[0] for k, v in curves.items()}).round(4).to_csv('market_equity.csv')
    pd.set_option('display.width', 200)
    print(f'{len(STOCKS)} stocks, 11 sector ETFs + SPY, {spy_eq.index[0].date()} to {px.index[-1].date()}, '
          f'monthly rebalance, {COST * 1e4:.0f} bps per trade, cash at T-bill rate\n')
    print(table.drop(columns='Years').to_string())
    print('\nStock strategies use 50 of today\'s large caps (survivorship bias flatters them); SPY and sector rows are bias-free.')
