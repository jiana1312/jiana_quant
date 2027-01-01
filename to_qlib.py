"""Write our US daily data in Qlib's binary format so RD-Agent can backtest on it.
Run: .venv/bin/python to_qlib.py   -> ~/rd-agent/work/.qlib/qlib_data/us_data

Same 50 stocks as market.py plus SPY (benchmark), 10 years of Yahoo daily bars.
Prices are dividend- and split-adjusted; `factor` = adjusted / raw close, volume divided by it (Qlib's convention).
Qlib bin layout: float32 little-endian, first value = start index in the calendar, then one value per calendar day."""
from pathlib import Path

import numpy as np
import pandas as pd

from app import fetch
from market import STOCKS

OUT = Path.home() / 'rd-agent/work/.qlib/qlib_data/us_data'
FIELDS = ('open', 'high', 'low', 'close', 'volume', 'factor')


def bars(t):
    d, _ = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=10y&interval=1d', 3600)
    r = d['chart']['result'][0]
    q = r['indicators']['quote'][0]
    df = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')},
                      index=pd.to_datetime(r['timestamp'], unit='s').normalize())
    df['adj'] = r['indicators']['adjclose'][0]['adjclose']
    df = df[~df.index.duplicated(keep='last')].dropna(subset=['close', 'adj'])
    f = df['adj'] / df['close']
    out = pd.DataFrame({'open': df.open * f, 'high': df.high * f, 'low': df.low * f, 'close': df.adj,
                        'volume': df.volume / f, 'factor': f})
    return out


def write(symbols):
    data = {t: bars(t) for t in symbols}
    cal = data['SPY'].index
    (OUT / 'calendars').mkdir(parents=True, exist_ok=True)
    (OUT / 'instruments').mkdir(exist_ok=True)
    (OUT / 'calendars/day.txt').write_text('\n'.join(d.strftime('%Y-%m-%d') for d in cal) + '\n')
    spans = {}
    for t, df in data.items():
        df = df.reindex(cal[cal >= df.index[0]])       # gaps stay NaN, as Qlib expects
        start = cal.get_loc(df.index[0])
        folder = OUT / 'features' / t.lower()
        folder.mkdir(parents=True, exist_ok=True)
        for field in FIELDS:
            np.hstack([start, df[field].to_numpy()]).astype('<f4').tofile(folder / f'{field}.day.bin')
        spans[t] = (df.index[0], df.index[-1])
    line = lambda t: f'{t}\t{spans[t][0]:%Y-%m-%d}\t{spans[t][1]:%Y-%m-%d}'
    (OUT / 'instruments/all.txt').write_text('\n'.join(line(t) for t in spans) + '\n')
    (OUT / 'instruments/us50.txt').write_text('\n'.join(line(t) for t in STOCKS) + '\n')
    return data, cal


if __name__ == '__main__':
    data, cal = write(STOCKS + ['SPY'])
    # self-check: read two files back and compare with the source
    for t in ('AAPL', 'SPY'):
        raw = np.fromfile(OUT / 'features' / t.lower() / 'close.day.bin', dtype='<f4')
        src = data[t]['close'].reindex(cal[int(raw[0]):]).to_numpy()
        assert len(raw) - 1 == len(src) and np.allclose(raw[1:], src, rtol=1e-6, equal_nan=True), t
    print(f'ok: {len(data)} instruments, {len(cal)} days ({cal[0]:%Y-%m-%d} to {cal[-1]:%Y-%m-%d}) -> {OUT}')
