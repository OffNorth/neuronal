"""Bougies 1 h récentes pour le direct. Crypto : Binance (data-api.binance.vision). Autres : Dukascopy (même source qu'à
l'entraînement : fichiers horaires du mois en cours et des 2 précédents), Yahoo en secours si Dukascopy est en retard."""
import json, lzma, struct, time, datetime as dt, urllib.request
import pandas as pd
from .markets import MARKETS, DUKA_DIV

UA = {'User-Agent': 'Mozilla/5.0'}
def _get(url, tries=4):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except Exception: pass
        time.sleep(2 * (k + 1))
    return None

def binance(sym, n=1000):
    rows = []
    end = None
    while len(rows) < n:
        url = f'https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1h&limit=1000' + (f'&endTime={end}' if end else '')
        b = _get(url)
        if not b: break
        k = json.loads(b)
        if not k: break
        rows = [(x[0] // 1000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])) for x in k] + rows
        end = k[0][0] - 1
        if len(k) < 1000: break
    return pd.DataFrame(rows, columns=['t', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('t')

def dukascopy(sym, months=3):
    rows, div = [], DUKA_DIV.get(sym, 1000); d = dt.date.today().replace(day=1)
    for _ in range(months):
        b = _get(f'https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month - 1:02d}/BID_candles_hour_1.bi5')
        if b:
            raw = lzma.decompress(b); base = int(dt.datetime(d.year, d.month, 1, tzinfo=dt.timezone.utc).timestamp())
            for i in range(len(raw) // 24):
                s, o, c, l, h, v = struct.unpack('>5if', raw[i * 24:(i + 1) * 24])
                if v > 0: rows.append((base + s, o / div, h / div, l / div, c / div, v))
        d = (d - dt.timedelta(days=1)).replace(day=1); time.sleep(1)
    return pd.DataFrame(rows, columns=['t', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('t')

def yahoo(sym):
    b = _get(f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1h&range=60d')
    if not b: return pd.DataFrame(columns=['t', 'o', 'h', 'l', 'c', 'v'])
    r = json.loads(b)['chart']['result'][0]; q = r['indicators']['quote'][0]
    df = pd.DataFrame({'t': r['timestamp'], 'o': q['open'], 'h': q['high'], 'l': q['low'], 'c': q['close'], 'v': q['volume']}).dropna()
    return df[df.t % 3600 == 0]

def recent(now=None):
    """{marché: bougies terminées} ; seules les bougies finies avant `now` sont gardées."""
    now = now or time.time(); out = {}
    for m, (src, sym, lsrc, lsym, _c) in MARKETS.items():
        df = binance(sym) if src == 'binance' else dukascopy(sym)
        if src != 'binance' and (df.empty or df.t.max() + 3600 < now - 3 * 3600):  # Dukascopy en retard → Yahoo
            y = yahoo(lsym)
            if not y.empty: df = y
        out[m] = df[df.t + 3600 <= now].sort_values('t').reset_index(drop=True)
    return out
