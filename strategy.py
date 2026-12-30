"""Self-tuning moving-average strategy, walk-forward.

Each quarter: score every (fast, slow) crossover on the trailing year, and replace the current
champion only if the best challenger beats it by MARGIN Sharpe. The champion then trades the
next quarter, which it has never seen. Only those out-of-sample quarters count in the results."""
import numpy as np
import pandas as pd
from gs_quant.timeseries import max_drawdown

FAST = (5, 10, 20, 30, 50)
SLOW = (50, 100, 150, 200)
TRAIN, TEST = 252, 63          # one year to tune, one quarter to trade
COST = 0.0005                  # 5 bps per position change
MARGIN = 0.10                  # challenger must beat champion's Sharpe by this to replace it


def sharpe(x):
    sd = x.std()
    return 0.0 if not sd or np.isnan(sd) else float(x.mean() / sd * np.sqrt(252))


def pnl(pos, r):
    return pos * r - pos.diff().abs().fillna(0) * COST


def walk_forward(s, on_round=None):
    r = s.pct_change().fillna(0)
    mas = {w: s.rolling(w).mean() for w in set(FAST + SLOW)}
    # long when fast > slow at yesterday's close, flat otherwise: no lookahead
    pos = {(f, sl): (mas[f] > mas[sl]).astype(float).shift(1).fillna(0) for f in FAST for sl in SLOW if f < sl}
    rets = {k: pnl(p, r) for k, p in pos.items()}
    start = max(SLOW)
    if len(s) < start + TRAIN + TEST:
        raise ValueError(f'This ticker has {len(s)} trading days of history; the strategy needs at least '
                         f'{start + TRAIN + TEST} (about {(start + TRAIN + TEST) / 252:.0f} years).')

    champion, rounds, live = None, [], []
    for t0 in range(start + TRAIN, len(s), TEST):
        train, test = slice(t0 - TRAIN, t0), slice(t0, min(t0 + TEST, len(s)))
        scores = {k: sharpe(v.iloc[train]) for k, v in rets.items()}
        best = max(scores, key=scores.get)
        old = champion
        if champion is None or scores[best] > scores[champion] + MARGIN:
            champion = best
        live.append(pos[champion].iloc[test])
        seg = pnl(pos[champion], r).iloc[test]
        rd = {'start': s.index[test.start].strftime('%Y-%m-%d'), 'end': s.index[test.stop - 1].strftime('%Y-%m-%d'),
              'fast': champion[0], 'slow': champion[1], 'train_sharpe': round(scores[champion], 2),
              'challenger': f'{best[0]}/{best[1]}', 'challenger_sharpe': round(scores[best], 2),
              'switched': champion != old, 'first': old is None,
              'return_pct': round(float(((1 + seg).prod() - 1) * 100), 2),
              'buy_hold_pct': round(float(((1 + r.iloc[test]).prod() - 1) * 100), 2)}
        rounds.append(rd)
        on_round and on_round(rd)

    p = pd.concat(live)
    strat, bh = pnl(p, r.loc[p.index]), r.loc[p.index]  # recomputed on the stitched path so switch costs count
    eq, bheq = (1 + strat).cumprod(), (1 + bh).cumprod()
    fmt = lambda x: [round(float(v), 4) for v in x]
    return {
        'dates': [d.strftime('%Y-%m-%d') for d in eq.index], 'equity': fmt(eq), 'buy_hold': fmt(bheq),
        'rounds': rounds,
        'stats': {'return_pct': float((eq.iloc[-1] - 1) * 100), 'buy_hold_pct': float((bheq.iloc[-1] - 1) * 100),
                  'sharpe': sharpe(strat), 'buy_hold_sharpe': sharpe(bh),
                  'max_dd_pct': float(max_drawdown(eq).iloc[-1] * 100),
                  'buy_hold_max_dd_pct': float(max_drawdown(bheq).iloc[-1] * 100),
                  'switches': sum(x['switched'] and not x['first'] for x in rounds),
                  'time_in_market_pct': float(p.mean() * 100)},
    }


if __name__ == '__main__':
    # Self-check on a synthetic random walk: changing the last price must not change any earlier result.
    rng = np.random.default_rng(0)
    idx = pd.bdate_range('2020-01-01', periods=1260)
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx)))), index=idx)
    a = walk_forward(s)
    s2 = s.copy(); s2.iloc[-1] *= 1.5
    b = walk_forward(s2)
    assert a['equity'][:-1] == b['equity'][:-1], 'lookahead: future price changed past equity'
    assert [(x['fast'], x['slow']) for x in a['rounds']] == [(x['fast'], x['slow']) for x in b['rounds']]
    assert abs(a['equity'][0] - 1) < 0.05 and len(a['rounds']) == len(range(452, 1260, 63))
    print(f"ok: {len(a['rounds'])} rounds, {a['stats']['switches']} switches, no lookahead")
