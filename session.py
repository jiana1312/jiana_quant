"""Open a GsSession from env vars. Usage: `from session import connect; connect()`."""
import os

from gs_quant.session import Environment, GsSession


def connect(scopes=('run_analytics',)):
    client_id = os.environ.get('GS_CLIENT_ID')
    client_secret = os.environ.get('GS_CLIENT_SECRET')
    if not client_id or not client_secret:
        raise RuntimeError('Set GS_CLIENT_ID and GS_CLIENT_SECRET (from https://marquee.gs.com/s/developer/myapps)')
    GsSession.use(Environment.PROD, client_id=client_id, client_secret=client_secret, scopes=scopes)
    return GsSession.current


if __name__ == '__main__':
    # Smoke test: authenticate, then resolve a USD 10y swap's par rate.
    from gs_quant.instrument import IRSwap

    connect()
    swap = IRSwap('Pay', '10y', 'USD')
    swap.resolve()
    print(f'Connected. USD 10y par rate: {swap.fixed_rate:.4%}')
