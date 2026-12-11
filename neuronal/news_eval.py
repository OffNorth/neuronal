"""Évalue les notes « news » enregistrées par le moteur (state/news.jsonl, observation seulement) :
les notes du jour J prévoient-elles le mouvement des 5 jours suivants ?
  python3 -m neuronal.news_eval [state/news.jsonl]
Il faut plusieurs mois de notes (des centaines de lignes) avant de conclure quoi que ce soit."""
import sys, json, urllib.request, numpy as np, pandas as pd
from .markets import MARKETS

H = 5

def closes(m):
    src, sym, live_src, live_sym, _ = MARKETS[m]
    if src == 'binance':
        u = f'https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1d&limit=1000'
        k = json.load(urllib.request.urlopen(u, timeout=30))
        return pd.Series({x[0] // 1000: float(x[4]) for x in k})
    from .extra import fetch
    return pd.Series(dict(fetch(live_sym))).sort_index()

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'state/news.jsonl'
    N = pd.DataFrame([json.loads(l) for l in open(path) if l.strip()])
    rows = []
    for m, g in N.groupby('market'):
        if m not in MARKETS: continue
        c = closes(m); r = np.log(c).diff(); vol = r.rolling(60, min_periods=20).std()
        for _, x in g.iterrows():
            i = c.index.searchsorted(x.day, side='right') - 1  # dernière clôture connue le jour J
            if i < 0 or i + H >= len(c): continue
            fwd = np.log(c.iloc[i + H] / c.iloc[i]) / (vol.iloc[i] * np.sqrt(H))
            rows.append((m, x.day, x.score, x.confidence, fwd))
    R = pd.DataFrame(rows, columns=['market', 'day', 'score', 'conf', 'fwd']).dropna()
    if len(R) < 20: print(f'{len(R)} notes avec 5 jours de recul : trop peu pour juger.'); return
    sig = R.score * R.conf
    ic = sig.corr(R.fwd, method='spearman')
    t = ic * np.sqrt((len(R) - 2) / max(1e-9, 1 - ic * ic))
    strong = R[(R.score.abs() >= 0.3) & (R.conf >= 0.5)]
    hit = (np.sign(strong.score) == np.sign(strong.fwd)).mean() if len(strong) else float('nan')
    print(f'{len(R)} notes ({R.day.nunique()} jours) · corrélation note × mouvement 5 j : {ic:+.3f} (t {t:+.1f})')
    print(f'notes nettes (|note| ≥ 0,3, confiance ≥ 0,5) : {len(strong)} · bon sens {hit:.0%} (hasard ≈ 50 %)')
    print('Par marché (corrélation) :')
    for m, g in R.groupby('market'):
        if len(g) >= 10: print(f'  {m:8s} {(g.score * g.conf).corr(g.fwd, method="spearman"):+.2f} ({len(g)})')
    print('À utiliser dans les décisions seulement si t > 2 sur plusieurs centaines de notes.')

if __name__ == '__main__':
    main()
