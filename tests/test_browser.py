"""Click through the whole site in real Chrome and fail on any JavaScript error.
Start `.venv/bin/python app.py`, then run `.venv/bin/python tests/test_browser.py`.
Needs `pip install -r requirements-dev.txt` and Google Chrome installed."""
import re
import sys

from playwright.sync_api import expect, sync_playwright

URL = 'http://localhost:8000'
failures, errors = [], []


def step(name, fn):
    try:
        fn()
        print('PASS ' + name)
    except Exception as e:
        print(f'FAIL {name}  ({str(e).splitlines()[0][:160]})')
        failures.append(name)


with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True)
    for label, viewport in [('desktop', {'width': 1440, 'height': 1000}), ('mobile', {'width': 390, 'height': 844})]:
        print(f'-- {label}')
        page = browser.new_page(viewport=viewport)
        page.on('pageerror', lambda e: errors.append(f'{label}: {e}'))
        # 400/502 responses are triggered on purpose below (bad and unknown tickers); anything else is a real error
        page.on('console', lambda m: m.type == 'error' and not re.search(r'status of (400|502)', m.text) and errors.append(f'{label} console: {m.text}'))
        page.goto(URL)
        page.evaluate('localStorage.clear()')
        page.reload()

        step('index board shows 5 indices with prices', lambda: (
            expect(page.locator('#board .index')).to_have_count(5, timeout=20000),
            expect(page.locator('#board .price').first).to_have_text(re.compile(r'^[\d,]+\.\d\d$'))))
        step('watchlist loads 9 default tickers', lambda: expect(page.locator('#wl tr[data-s]')).to_have_count(9, timeout=20000))
        step('detail chart opens on S&P 500 with stats', lambda: (
            expect(page.locator('#dh')).to_have_text('S&P 500', timeout=20000),
            expect(page.locator('#stats dd')).to_have_count(5)))
        step('sector bars show 11 sectors', lambda: expect(page.locator('#bars .track')).to_have_count(11, timeout=20000))
        step('movers table filled', lambda: expect(page.locator('#mv tr[data-s]').first).to_be_visible(timeout=20000))
        step('headlines filled', lambda: expect(page.locator('#news li a').first).to_be_visible(timeout=20000))
        # setup checks scroll out of the 400-entry server log after heavy use, so check a step every page load triggers
        step('activity log shows backend steps', lambda: expect(page.locator('#log')).to_contain_text('Fetch index board', timeout=20000))
        step('no horizontal overflow', lambda: (lambda w: w <= viewport['width'] or (_ for _ in ()).throw(AssertionError(f'page is {w}px wide')))(
            page.evaluate('document.documentElement.scrollWidth')))

        def click_watch():
            page.locator('#wl tr[data-s="NVDA"]').click()
            expect(page.locator('#dh')).to_have_text('NVIDIA Corporation', timeout=20000)
            expect(page.locator('#wl tr[data-s="NVDA"]')).to_have_class('active')
        step('clicking a watchlist row opens it', click_watch)

        def ranges():
            for r in ('3mo', '5y'):
                page.locator(f'#ranges button[data-r="{r}"]').click()
                expect(page.locator(f'#ranges button[data-r="{r}"]')).to_have_attribute('aria-pressed', 'true')
                expect(page.locator('#dsub')).to_contain_text('trading days', timeout=20000)
        step('range buttons switch the chart', ranges)

        def add_remove():
            page.fill('#addInput', 'tsla')
            page.locator('#addForm button').click()
            expect(page.locator('#dh')).to_have_text('Tesla, Inc.', timeout=20000)
            page.fill('#addInput', 'COST')
            page.press('#addInput', 'Enter')
            expect(page.locator('#wl tr[data-s="COST"]')).to_be_visible(timeout=20000)
            page.locator('[data-rm="COST"]').click()
            expect(page.locator('#wl tr[data-s="COST"]')).to_have_count(0, timeout=20000)
            page.reload()
            expect(page.locator('#wl tr[data-s]')).to_have_count(9, timeout=20000)  # TSLA already there, COST removed: persisted
        step('add and remove tickers, list persists after reload', add_remove)

        def bad_ticker():
            page.fill('#addInput', 'not a ticker!')
            page.locator('#addForm button').click()
            expect(page.locator('#wlErr')).to_be_visible()
            expect(page.locator('#wlErr')).to_contain_text('Use a ticker symbol')
        step('invalid ticker shows a clear error', bad_ticker)

        def unknown_ticker():
            page.fill('#addInput', 'ZZZZZQ')
            page.locator('#addForm button').click()
            expect(page.locator('#dErr')).to_be_visible(timeout=20000)
            expect(page.locator('#wl tr[data-s="ZZZZZQ"]')).to_contain_text('No data', timeout=20000)
            page.locator('[data-rm="ZZZZZQ"]').click()
        step('unknown ticker shows an error, not a crash', unknown_ticker)

        def index_click():
            page.locator('#board .index').nth(1).click()
            expect(page.locator('#dh')).to_have_text('Nasdaq Composite', timeout=20000)
        step('clicking an index opens it', index_click)

        def tune():
            page.locator('#tuneBtn').click()
            expect(page.locator('#tOut')).to_be_visible(timeout=30000)
            expect(page.locator('#tRounds tr').first).to_be_visible()
            expect(page.locator('#tStats dd')).to_have_count(6)
            expect(page.locator('#log')).to_contain_text('Self-tuning result', timeout=10000)
        step('self-tuning strategy runs and reports', tune)

        def short_history():
            page.fill('#addInput', 'CRCL')
            page.locator('#addForm button').click()
            expect(page.locator('#dsub')).to_contain_text('CRCL', timeout=20000)
            page.locator('#tuneBtn').click()
            expect(page.locator('#tErr')).to_contain_text('needs at least', timeout=20000)
            page.locator('[data-rm="CRCL"]').click()
        step('strategy on a short-history ticker explains why it cannot run', short_history)

        def movers_tabs():
            for k in ('day_losers', 'most_actives'):
                page.locator(f'#tabs button[data-k="{k}"]').click()
                expect(page.locator(f'#tabs button[data-k="{k}"]')).to_have_attribute('aria-selected', 'true')
                expect(page.locator('#mv')).to_have_attribute('aria-busy', 'false', timeout=20000)  # old rows stay until the new list lands
                expect(page.locator('#mv tr[data-s]').first).to_be_visible(timeout=20000)
            sym = page.locator('#mv tr[data-s]').first.get_attribute('data-s')
            page.locator('#mv tr[data-s]').first.click()
            expect(page.locator('#dsub')).to_contain_text(sym, timeout=20000)
        step('movers tabs switch and rows open charts', movers_tabs)

        def keyboard():
            page.locator('#wl tr[data-s="AAPL"]').focus()
            page.keyboard.press('Enter')
            expect(page.locator('#dh')).to_have_text('Apple Inc.', timeout=20000)
        step('keyboard Enter opens a watchlist row', keyboard)

        page.screenshot(path=f'tests/screenshot-{label}.png', full_page=True)
        page.close()
    browser.close()

for e in errors:
    print('JS ERROR ' + e)
print(f'\n{len(failures)} failure(s), {len(errors)} JavaScript error(s)')
sys.exit(1 if failures or errors else 0)
