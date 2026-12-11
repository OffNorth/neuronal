"""Données supplémentaires (Yahoo, quotidien, tout l'historique) :
  - MACRO : peur (VIX), taux américains, dollar, crédit, pétrole, cuivre — servent de contexte à tous les marchés ;
  - EXTRA : ~100 autres marchés (ETF, actions, devises, contrats à terme, indices, crypto) — servent seulement
    d'exemples d'entraînement en plus (plus de données → réseaux plus grands possibles), jamais tradés.
  python3 -m neuronal.extra      → data/yahoo/<ticker>.json  (jour = date locale de la séance)"""
import os, json, time, urllib.request, urllib.parse

ND = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'yahoo')

MACRO = ['^VIX', '^TNX', '^IRX', '^FVX', 'DX-Y.NYB', 'HYG', 'LQD', 'TLT', 'CL=F', 'HG=F']
EXTRA = [
    # ETF actions / secteurs / pays
    'SPY', 'QQQ', 'IWM', 'DIA', 'EFA', 'EEM', 'VGK', 'EWJ', 'FXI', 'EWZ', 'EWG', 'EWU', 'EWC', 'EWA', 'EWY', 'EWT',
    'XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB', 'SMH', 'XBI', 'KRE', 'GDX', 'XME', 'IYR',
    # matières premières et obligations
    'GLD', 'SLV', 'USO', 'UNG', 'DBA', 'DBC', 'IEF', 'SHY', 'TIP', 'EMB',
    # devises
    'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'USDCAD=X', 'USDCHF=X', 'NZDUSD=X', 'EURJPY=X', 'GBPJPY=X', 'EURGBP=X', 'USDMXN=X',
    # contrats à terme
    'RTY=F', 'NG=F', 'ZC=F', 'ZW=F', 'ZS=F', 'ZN=F', 'ZB=F', 'KC=F', 'SB=F', 'CC=F', 'PL=F', 'PA=F', 'LE=F',
    # indices mondiaux
    '^N225', '^FTSE', '^GDAXI', '^FCHI', '^HSI', '^STOXX50E', '^AXJO', '^BSESN', '^KS11', '^BVSP',
    # actions
    'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'NVDA', 'TSLA', 'JPM', 'BAC', 'XOM', 'CVX', 'JNJ', 'PG', 'KO', 'PEP',
    'WMT', 'HD', 'UNH', 'V', 'MA', 'INTC', 'CSCO', 'ORCL', 'IBM', 'GE', 'CAT', 'BA', 'DIS', 'NFLX', 'AMD', 'COST',
    # autres crypto (Yahoo : jour UTC)
    'ADA-USD', 'DOGE-USD', 'LTC-USD', 'BCH-USD', 'LINK-USD', 'XLM-USD', 'TRX-USD', 'ETC-USD', 'DOT-USD', 'AVAX-USD',
]

def path(t): return os.path.join(ND, t.replace('^', '_').replace('=', '_') + '.json')

def fetch(t):
    url = f'https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(t)}?interval=1d&period1=0&period2={int(time.time())}'
    for k in range(5):
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30))
            r = j['chart']['result'][0]; off = r['meta'].get('gmtoffset', 0)
            q = r['indicators']['quote'][0]; adj = r['indicators'].get('adjclose', [{}])[0].get('adjclose')
            c = adj or q['close']
            rows = [((ts + off) // 86400 * 86400, x) for ts, x in zip(r['timestamp'], c) if x is not None and x > 0]
            return rows
        except Exception as e:
            print(t, 'erreur', e, flush=True); time.sleep(5 * (k + 1))
    return None

def load(t):
    """[(jour, clôture)] ou None."""
    p = path(t)
    return json.load(open(p)) if os.path.exists(p) else None

def main():
    os.makedirs(ND, exist_ok=True)
    for t in MACRO + EXTRA:
        if os.path.exists(path(t)): continue
        rows = fetch(t)
        if rows: json.dump(rows, open(path(t), 'w')); print(t, len(rows), flush=True)
        time.sleep(1)

if __name__ == '__main__':
    main()
