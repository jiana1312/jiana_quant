"""API checks against a running server. Start `.venv/bin/python app.py`, then run `.venv/bin/python tests/test_api.py`."""
import json
import math
import sys
import urllib.error
import urllib.request

BASE = 'http://localhost:8000'
failures = []


def strict(raw):
    def bad(c):
        raise ValueError(f'non-standard JSON constant {c}: the browser cannot parse this')
    return json.loads(raw, parse_constant=bad)


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, cond, detail=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  ({detail})' if detail and not cond else ''))
    cond or failures.append(name)


def api(name, path, code=200):
    status, body = get(path)
    try:
        data = strict(body)
    except ValueError as e:
        check(f'{name}: strict JSON', False, str(e))
        return None
    check(f'{name}: HTTP {code}', status == code, f'got {status}: {body[:120]}')
    return data


def finite(xs):
    return all(x is None or (isinstance(x, (int, float)) and math.isfinite(x)) for x in xs)


status, html = get('/')
check('page loads', status == 200 and '<title>Market floor</title>' in html)
check('unknown path is 404', get('/nope')[0] == 404)

d = api('overview', '/api/overview')
if d:
    check('overview: 5 indices', len(d['indices']) == 5, len(d['indices']))
    check('overview: 11 sectors', len(d['sectors']) == 11, len(d['sectors']))
    check('overview: prices positive', all(q['price'] > 0 and q['prev'] > 0 for q in d['indices'] + d['sectors']))
    check('overview: sparklines present', all(len(q['spark']) > 1 for q in d['indices']))

d = api('quotes', '/api/quotes?symbols=AAPL,MSFT,BRK-B')
check('quotes: 3 valid symbols', d is not None and [q['symbol'] for q in d] == ['AAPL', 'MSFT', 'BRK-B'], d and [q['symbol'] for q in d])
d = api('quotes, unknown symbol dropped', '/api/quotes?symbols=AAPL,ZZZZZQ')
check('quotes: unknown symbol skipped, valid kept', d is not None and [q['symbol'] for q in d] == ['AAPL'])
d = api('quotes, injection filtered', '/api/quotes?symbols=AAPL,..%2Fetc,%3Cscript%3E')
check('quotes: unsafe symbols rejected', d is not None and [q['symbol'] for q in d] == ['AAPL'])
check('quotes: empty list', api('quotes empty', '/api/quotes?symbols=') == [])
d = api('quotes, cap', '/api/quotes?symbols=' + ','.join(['AAPL'] * 40))
check('quotes: capped at 30', d is not None and len(d) <= 30)

for rng in ('3mo', '6mo', '1y', '2y', '5y'):
    d = api(f'stock {rng}', f'/api/stock?ticker=MSFT&range={rng}')
    if d:
        check(f'stock {rng}: series aligned', len(d['dates']) == len(d['close']) == len(d['ma50']) == len(d['vol22']) > 40)
        check(f'stock {rng}: numbers finite', finite(d['close'] + d['ma50'] + d['vol22'] + list(d['stats'].values())))
d = api('stock index', '/api/stock?ticker=%5EGSPC&range=1y')
check('stock: index works', d is not None and d['ticker'] == '^GSPC')
api('stock bad range', '/api/stock?ticker=MSFT&range=7y', 400)
api('stock bad ticker', '/api/stock?ticker=a%3Cb&range=1y', 400)
d = api('stock unknown ticker', '/api/stock?ticker=ZZZZZQ&range=1y', 502)
check('stock unknown: readable error', d is not None and 'error' in d)

d = api('strategy SPY', '/api/strategy?ticker=SPY')
if d:
    check('strategy: ~33 quarters', 25 <= len(d['rounds']) <= 40, len(d['rounds']))
    check('strategy: curves aligned', len(d['dates']) == len(d['equity']) == len(d['buy_hold']))
    check('strategy: numbers finite', finite(d['equity'] + d['buy_hold'] + list(d['stats'].values())))
    check('strategy: quarters contiguous', all(a['end'] < b['start'] for a, b in zip(d['rounds'], d['rounds'][1:])))
d = api('strategy short history', '/api/strategy?ticker=CRCL', 400)  # listed June 2025
check('strategy short history: says how much history is needed', d is not None and 'needs at least' in d.get('error', ''))
api('strategy unknown ticker', '/api/strategy?ticker=ZZZZZQ', 502)
api('strategy bad ticker', '/api/strategy?ticker=a%3Cb', 400)

for kind in ('day_gainers', 'day_losers', 'most_actives'):
    d = api(f'movers {kind}', f'/api/movers?type={kind}')
    check(f'movers {kind}: rows', d is not None and len(d) > 0)
api('movers bad kind', '/api/movers?type=evil', 400)
d = api('news', '/api/news?q=NVDA')
check('news: articles with https links', d is not None and len(d) > 0 and all((n['link'] or '').startswith('https://') for n in d))
check('news: empty query', api('news empty', '/api/news?q=') == [])

log = api('log', '/api/log')
check('log: setup checks recorded', log is not None and {'Check gs_quant import', 'Check skill install', 'GS session'} <= {x['step'] for x in log})
check('log: setup checks passed', log is not None and all(x['ok'] for x in log if x['step'].startswith('Check')))
if log:
    newer = api('log since', f"/api/log?since={log[-1]['id']}")
    check('log: since returns only newer entries', newer is not None and all(x['id'] > log[-1]['id'] for x in newer))

print(f'\n{len(failures)} failure(s)' + (': ' + ', '.join(failures) if failures else ''))
sys.exit(1 if failures else 0)
