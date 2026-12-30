"""Local market site: live overview + gs_quant.timeseries analytics + a log of every backend step.
Run: .venv/bin/python app.py  ->  http://localhost:8000
GS session is simulated (no Marquee credentials): prices come from Yahoo Finance public endpoints,
analytics run locally through gs_quant's own timeseries functions."""
import gzip
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

import pandas as pd
from gs_quant.timeseries import Window, max_drawdown, moving_average, returns, volatility

from strategy import walk_forward

INDICES = ['^GSPC', '^IXIC', '^DJI', '^RUT', '^VIX']
SECTORS = {'XLK': 'Technology', 'XLC': 'Communication', 'XLY': 'Consumer discretionary', 'XLF': 'Financials',
           'XLV': 'Health care', 'XLI': 'Industrials', 'XLE': 'Energy', 'XLB': 'Materials',
           'XLP': 'Consumer staples', 'XLU': 'Utilities', 'XLRE': 'Real estate'}
SYMBOL = re.compile(r'[A-Z0-9.^=-]{1,12}')
LOG = deque(maxlen=400)
PINNED = []  # startup checks: kept forever so the GS-session notice never scrolls away
CACHE = {}  # url -> (time, json)
POOL = ThreadPoolExecutor(16)   # leaf downloads only
GROUPS = ThreadPoolExecutor(4)  # tasks that wait on POOL; separate so they can never starve it


def log(step, detail, ok=True, ms=None, pinned=False):
    (PINNED if pinned else LOG).append({'id': time.time_ns(), 'time': datetime.now().strftime('%H:%M:%S'), 'step': step,
                'detail': detail, 'ok': ok, 'ms': ms})


def fetch(url, ttl=30):
    """Returns (json, ms); ms is None on a cache hit."""
    hit = CACHE.get(url)
    if hit and time.time() - hit[0] < ttl:
        return hit[1], None
    t = time.time()
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept-Encoding': 'gzip'})
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read()
        data = json.loads(gzip.decompress(raw) if resp.headers.get('Content-Encoding') == 'gzip' else raw)
    if len(CACHE) > 500:  # drop entries older than the longest TTL (1h) so memory stays flat
        for k in [k for k, (ts, _) in CACHE.items() if time.time() - ts > 3600]:
            CACHE.pop(k, None)
    CACHE[url] = (time.time(), data)
    return data, int((time.time() - t) * 1000)


def quote_one(sym):
    d, ms = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(sym)}?range=1d&interval=5m')
    r = d['chart']['result'][0]
    m = r['meta']
    price, prev = m['regularMarketPrice'], m.get('chartPreviousClose') or m.get('previousClose')
    spark = [round(c, 4) for c in (r['indicators']['quote'][0].get('close') or []) if c is not None]
    return {'symbol': sym, 'name': m.get('shortName') or m.get('longName') or sym, 'price': price, 'prev': prev,
            'change': price - prev, 'pct': (price / prev - 1) * 100, 'currency': m.get('currency', ''),
            'time': m.get('regularMarketTime'), 'spark': spark}, ms


def quotes(symbols, label):
    t = time.time()
    out, fetched, errors = [], 0, []
    for sym, fut in [(s, POOL.submit(quote_one, s)) for s in symbols]:
        try:
            q, ms = fut.result()
            fetched += ms is not None
            out.append(q)
        except Exception as e:
            errors.append(f'{sym}: {e}')
    detail = f'{len(out)} quotes ({fetched} fetched, {len(out) - fetched} from 30s cache)'
    log(f'Fetch {label}', detail + (f'\nFailed: {"; ".join(errors)}' if errors else ''), not errors,
        int((time.time() - t) * 1000))
    return out


def analyse(ticker, rng):
    d, ms = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}?range={rng}&interval=1d', 300)
    r = d['chart']['result'][0]
    s = pd.Series(r['indicators']['quote'][0]['close'],
                  index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna()
    s = s[~s.index.duplicated(keep='last')]
    log('Fetch daily history', f'{ticker}, {rng}: {len(s)} daily closes', ms=ms)
    t = time.time()
    # full windows only: no values computed from a partial window
    vol, ma, dd = volatility(s, Window(22, 22)), moving_average(s, Window(50, 50)), max_drawdown(s)
    log('Run gs_quant analytics', f'{ticker}: volatility(22d), moving_average(50d), max_drawdown(), returns()',
        ms=int((time.time() - t) * 1000))
    fmt = lambda x: [None if pd.isna(v) else round(float(v), 4) for v in x]
    m = r['meta']
    return {
        'ticker': ticker, 'name': m.get('longName') or m.get('shortName') or ticker, 'currency': m.get('currency', ''),
        'dates': [d.strftime('%Y-%m-%d') for d in s.index],
        'close': fmt(s), 'ma50': fmt(ma.reindex(s.index)), 'vol22': fmt(vol.reindex(s.index)),
        'stats': {
            'last': float(s.iloc[-1]),
            'period_return_pct': float((s.iloc[-1] / s.iloc[0] - 1) * 100),
            'vol22_pct': float(vol.iloc[-1]),
            'max_drawdown_pct': float(dd.iloc[-1] * 100),
            'last_day_return_pct': float(returns(s).iloc[-1] * 100),
            'high_52w': m.get('fiftyTwoWeekHigh'), 'low_52w': m.get('fiftyTwoWeekLow'),
        },
    }


def tune(ticker):
    d, ms = fetch(f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}?range=10y&interval=1d', 3600)
    r = d['chart']['result'][0]
    s = pd.Series(r['indicators']['quote'][0]['close'],
                  index=pd.to_datetime(r['timestamp'], unit='s').normalize()).dropna()
    s = s[~s.index.duplicated(keep='last')]
    log('Fetch 10-year history', f'{ticker}: {len(s)} daily closes for the self-tuning strategy', ms=ms)

    def on_round(x):
        if x['first']:
            verdict = f"Starting with {x['fast']}/{x['slow']} (train Sharpe {x['train_sharpe']})"
        elif x['switched']:
            verdict = f"Switched to {x['fast']}/{x['slow']}: Sharpe {x['train_sharpe']} beat the old setting by more than the margin"
        elif x['challenger'] == f"{x['fast']}/{x['slow']}":
            verdict = f"Kept {x['fast']}/{x['slow']}: still the best of 18 settings (train Sharpe {x['train_sharpe']})"
        else:
            verdict = f"Kept {x['fast']}/{x['slow']} (train Sharpe {x['train_sharpe']}); best challenger {x['challenger']} at {x['challenger_sharpe']} did not beat it by enough"
        log(f"Tune round {x['start']}", f"{verdict}\nNext quarter: strategy {x['return_pct']:+.2f}%, buy and hold {x['buy_hold_pct']:+.2f}%")

    t = time.time()
    out = walk_forward(s, on_round)
    st = out['stats']
    log('Self-tuning result', f"{ticker}: strategy {st['return_pct']:+.1f}% vs buy and hold {st['buy_hold_pct']:+.1f}%, "
        f"{len(out['rounds'])} rounds, {st['switches']} switches", ms=int((time.time() - t) * 1000))
    return dict(out, ticker=ticker)


def movers(kind):
    d, ms = fetch(f'https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds={kind}&count=10', 60)
    rows = [{'symbol': q['symbol'], 'name': q.get('shortName', q['symbol']), 'price': q.get('regularMarketPrice'),
             'pct': q.get('regularMarketChangePercent'), 'volume': q.get('regularMarketVolume')}
            for q in d['finance']['result'][0]['quotes']]
    log('Fetch market movers', f'{kind.replace("_", " ")}: {len(rows)} stocks', ms=ms)
    return rows


def news(q):
    d, ms = fetch(f'https://query1.finance.yahoo.com/v1/finance/search?q={quote(q)}&quotesCount=0&newsCount=6', 300)
    items = [{'title': n['title'], 'publisher': n.get('publisher'), 'link': n.get('link'),
              'time': n.get('providerPublishTime')} for n in d.get('news', [])]
    log('Fetch headlines', f'{q}: {len(items)} articles', ms=ms)
    return items


def setup_checks():
    py = sys.executable
    for step, cmd in [('Check gs_quant import', [py, '-c', 'import gs_quant; print("gs_quant", gs_quant.__version__)']),
                      ('Check skill install', [py, '-m', 'gs_quant.skills', 'list'])]:
        r = subprocess.run(cmd, capture_output=True, text=True)
        log(step, (r.stdout or r.stderr).strip(), r.returncode == 0, pinned=True)
    log('GS session', 'Simulated. No Marquee credentials, so GsSession is not opened. Prices come from Yahoo Finance.', pinned=True)


class Handler(BaseHTTPRequestHandler):
    def send(self, body, ctype='application/json', code=200):
        b = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == '/':
                return self.send(open('dashboard.html').read(), 'text/html; charset=utf-8')
            if u.path == '/api/log':
                since = int(q.get('since', 0))
                return self.send(sorted((x for x in PINNED + list(LOG) if x['id'] > since), key=lambda x: x['id']))
            if u.path == '/api/overview':
                idx = GROUPS.submit(quotes, INDICES, 'index board')  # both groups in parallel
                sec = quotes(list(SECTORS), 'sector ETFs')
                return self.send({'indices': idx.result(), 'sectors': [dict(x, sector=SECTORS[x['symbol']]) for x in sec]})
            # trust boundary: only plain symbols / known values reach outbound URLs
            if u.path == '/api/quotes':
                syms = [s for s in q.get('symbols', '').upper().split(',') if SYMBOL.fullmatch(s)][:30]
                return self.send(quotes(syms, 'watchlist'))
            if u.path == '/api/stock':
                ticker, rng = q.get('ticker', 'AAPL').upper(), q.get('range', '1y')
                if not SYMBOL.fullmatch(ticker) or rng not in ('3mo', '6mo', '1y', '2y', '5y'):
                    return self.send({'error': 'Use a ticker like AAPL and a range of 3mo to 5y.'}, code=400)
                return self.send(analyse(ticker, rng))
            if u.path == '/api/strategy':
                ticker = q.get('ticker', 'AAPL').upper()
                if not SYMBOL.fullmatch(ticker):
                    return self.send({'error': 'Use a ticker like AAPL.'}, code=400)
                try:
                    return self.send(tune(ticker))
                except ValueError as e:
                    return self.send({'error': str(e)}, code=400)
            if u.path == '/api/movers':
                kind = q.get('type', 'day_gainers')
                if kind not in ('day_gainers', 'day_losers', 'most_actives'):
                    return self.send({'error': 'Unknown movers list.'}, code=400)
                return self.send(movers(kind))
            if u.path == '/api/news':
                term = q.get('q', '')[:40]
                return self.send(news(term) if term else [])
        except Exception as e:
            log(f'Request failed: {u.path}', str(e), ok=False)
            return self.send({'error': f'Yahoo Finance did not return data: {e}'}, code=502)
        self.send('not found', 'text/plain', 404)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    threading.Thread(target=setup_checks, daemon=True).start()  # don't block serving on the subprocess checks
    print('Market floor on http://localhost:8000')
    ThreadingHTTPServer(('127.0.0.1', 8000), Handler).serve_forever()
