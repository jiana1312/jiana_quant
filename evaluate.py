"""Success rate of the self-tuning strategy against the market, across a basket of real tickers.
Run: .venv/bin/python evaluate.py   (writes results.csv)

For each ticker, out-of-sample only (quarters the strategy never trained on):
  vs its own buy and hold: return, Sharpe, max drawdown, share of quarters won
  vs the market (SPY buy and hold over the same dates): return
Prices are Yahoo daily closes (split-adjusted, dividends excluded) for both sides; no interest on cash."""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from app import fetch
from strategy import walk_forward

# shortcut: today's large caps, so survivorship bias flatters buy and hold; use point-in-time index members to remove it
UNIVERSE = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'AVGO', 'ORCL', 'ADBE', 'CRM', 'CSCO', 'INTC', 'AMD', 'QCOM',
    'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'V', 'MA', 'AXP', 'BRK-B',
    'JNJ', 'UNH', 'PFE', 'MRK', 'ABBV', 'LLY', 'TMO',
    'WMT', 'PG', 'KO', 'PEP', 'COST', 'MCD', 'NKE', 'HD', 'DIS',
    'XOM', 'CVX', 'COP', 'CAT', 'BA', 'GE', 'HON', 'UPS', 'NEE',
    'SPY', 'QQQ', 'IWM', 'DIA', 'XLK', 'XLF', 'XLE', 'XLV', 'XLP', 'XLU',
]


def closes(t):
    d, _ = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=10y&interval=1d', 3600)
    r = d['chart']['result'][0]
    s = pd.Series(r['indicators']['quote'][0]['close'], index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna()
    return s[~s.index.duplicated(keep='last')]


def evaluate(t, spy):
    out = walk_forward(closes(t))
    st, dates = out['stats'], pd.to_datetime(out['dates'])
    years = len(dates) / 252
    ann = lambda total_pct: ((1 + total_pct / 100) ** (1 / years) - 1) * 100
    m = spy.reindex(dates).ffill()
    mkt = (m.iloc[-1] / m.iloc[0] - 1) * 100
    return {'ticker': t, 'years': round(years, 1),
            'strat_ann': ann(st['return_pct']), 'hold_ann': ann(st['buy_hold_pct']), 'spy_ann': ann(mkt),
            'strat_sharpe': st['sharpe'], 'hold_sharpe': st['buy_hold_sharpe'],
            'strat_dd': st['max_dd_pct'], 'hold_dd': st['buy_hold_max_dd_pct'],
            # ties (fully invested all quarter) are excluded: only quarters where the strategy did something different count
            'quarters_won': np.mean(w) * 100 if (w := [x['return_pct'] > x['buy_hold_pct'] for x in out['rounds'] if abs(x['return_pct'] - x['buy_hold_pct']) > 0.01]) else np.nan,
            'invested': st['time_in_market_pct'], 'switches': st['switches']}


if __name__ == '__main__':
    spy = closes('SPY')
    rows, failed = [], []
    with ThreadPoolExecutor(8) as ex:
        for t, fut in [(t, ex.submit(evaluate, t, spy)) for t in UNIVERSE]:
            try:
                rows.append(fut.result())
            except Exception as e:
                failed.append(f'{t} ({e})')
    df = pd.DataFrame(rows).set_index('ticker').round(2)
    df.to_csv('results.csv')
    n = len(df)
    rate = lambda mask: f'{mask.sum():>3}/{n}  {mask.mean() * 100:5.1f}%'
    ex_hold, ex_spy = df.strat_ann - df.hold_ann, df.strat_ann - df.spy_ann
    print(f'Self-tuning MA strategy, {n} tickers, ~{df.years.median():.1f} years out of sample each\n')
    print('Success rate (strategy better than ...)')
    print(f'  own buy and hold, annual return   {rate(ex_hold > 0)}')
    print(f'  own buy and hold, Sharpe          {rate(df.strat_sharpe > df.hold_sharpe)}')
    print(f'  own buy and hold, max drawdown    {rate(df.strat_dd > df.hold_dd)}')
    print(f'  market (SPY), annual return       {rate(ex_spy > 0)}')
    print(f'\nQuarters won vs own hold (ties excluded): median {df.quarters_won.median():.1f}%, mean {df.quarters_won.mean():.1f}%')
    print(f'Excess annual return vs own hold:  median {ex_hold.median():+.2f} pts, mean {ex_hold.mean():+.2f} pts')
    print(f'Excess annual return vs SPY:       median {ex_spy.median():+.2f} pts, mean {ex_spy.mean():+.2f} pts')
    print(f'Average time invested: {df.invested.mean():.0f}%')
    print('\nBest 5 vs own hold:\n' + (ex_hold.sort_values().tail(5)[::-1].round(2).to_string()))
    print('Worst 5 vs own hold:\n' + (ex_hold.sort_values().head(5).round(2).to_string()))
    if failed:
        print('\nSkipped: ' + ', '.join(failed), file=sys.stderr)
    print('\nPer-ticker detail: results.csv')
