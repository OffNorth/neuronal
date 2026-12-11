"""Téléchargement de l'historique en bougies 1 h (UTC) → data/<marché>-1h.csv.gz (t, o, h, l, c, v).
  python3 -m neuronal.history [année de début]
Crypto : fichiers mensuels publics de Binance (data.binance.vision). Autres : bougies horaires mensuelles de Dukascopy
(une requête par mois, pauses et réessais : le service limite le débit). Reprend là où il s'est arrêté (cache data/raw/)."""
import io, lzma, os, struct, sys, time, zipfile, datetime as dt, urllib.request
import pandas as pd
from .markets import MARKETS, DUKA_DIV

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
RAW = os.path.join(ROOT, 'raw')
UA = {'User-Agent': 'Mozilla/5.0'}

def get(url, tries=12, pause=2.0):
    for k in range(tries):
        wait = pause * (k + 1)
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            if e.code == 429: wait = min(60 * (k + 1), 600)  # débit limité : longue pause
        except Exception:
            pass
        time.sleep(wait)
    raise RuntimeError(f'échec : {url}')

def cached(name, url, pause):
    path = os.path.join(RAW, name)
    if os.path.exists(path): return open(path, 'rb').read() or None
    data = get(url, pause=pause); os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'wb').write(data or b''); time.sleep(pause); return data

def months(y0):
    d = dt.date(y0, 1, 1); today = dt.date.today()
    while d < today.replace(day=1):
        yield d.year, d.month
        d = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)

def binance(sym, y0):
    rows = []
    for y, m in months(y0):
        z = cached(f'binance/{sym}-{y}-{m:02d}.zip', f'https://data.binance.vision/data/spot/monthly/klines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip', 0.2)
        if not z: continue
        for line in zipfile.ZipFile(io.BytesIO(z)).read(zipfile.ZipFile(io.BytesIO(z)).namelist()[0]).decode().splitlines():
            p = line.split(',')
            if not p[0].isdigit(): continue
            t = int(p[0]); t = t // 1000000 if t > 1e14 else t // 1000  # millisecondes (microsecondes depuis 2025)
            rows.append((t, float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])))
    return rows

def dukascopy(sym, y0):
    rows, div = [], DUKA_DIV.get(sym, 1000)
    for y, m in months(y0):
        b = cached(f'duka/{sym}-{y}-{m:02d}.bi5', f'https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m - 1:02d}/BID_candles_hour_1.bi5', 4)
        if not b: continue
        raw = lzma.decompress(b); base = int(dt.datetime(y, m, 1, tzinfo=dt.timezone.utc).timestamp())
        for i in range(len(raw) // 24):
            s, o, c, l, h, v = struct.unpack('>5if', raw[i * 24:(i + 1) * 24])
            if v > 0: rows.append((base + s, o / div, h / div, l / div, c / div, v))  # bougies sans échange (marché fermé) retirées
    return rows

def main():
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2017
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else list(MARKETS)  # ex. : 2017 silver,eurusd
    for k, (src, sym, *_rest) in MARKETS.items():
        if k not in only: continue
        rows = binance(sym, y0) if src == 'binance' else dukascopy(sym, y0)
        df = pd.DataFrame(rows, columns=['t', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('t').sort_values('t')
        df.to_csv(os.path.join(ROOT, f'{k}-1h.csv.gz'), index=False)
        print(f'{k:8s} {len(df):7d} bougies · {pd.to_datetime(df.t.iloc[0], unit="s").date()} → {pd.to_datetime(df.t.iloc[-1], unit="s").date()}', flush=True)

if __name__ == '__main__':
    main()
