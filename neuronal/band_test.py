"""Bande anti-frais pour le moteur (12/12/2026) : les positions hors échantillon de « règle + ajustement IA » (et de la règle
seule) rejouées dans un carnet en dollars comme engine/src/book.rs — montant = position × RISK_PCT % du capital / vol du marché,
montants qui dérivent avec les prix, frais = |montant échangé| × coût/2 — avec ou sans bande : on ne retouche une position que
si l'écart entre le montant voulu et le montant tenu dépasse `bande` × montant voulu (ou si le sens change).

  MODEL=mix SEEDS=5 python3 -m neuronal.band_test
"""
import os, numpy as np, pandas as pd
from . import swing

RISK = .002  # RISK_PCT 0,2 % du moteur
BANDS = [0, .1, .25, .5]


def oos_positions():
    D = swing.build()
    swing.FEATS = [c for c in D.columns if c.startswith(('m', 'all_', 'vr', 'dd', 'up', 'x_')) and c != 'mid']
    kind = os.environ.get('MODEL', 'mix'); seeds = int(os.environ.get('SEEDS', 5))
    out = []
    for yr in range(int(os.environ.get('FIRST', 2016)), D.year.max() + 1):
        tr = np.where(D.year < yr - 1)[0]; va = np.where(D.year == yr - 1)[0]; te = np.where((D.year == yr) & (D.mid < swing.NCORE))[0]
        pt, pv, va2 = swing.model_preds(D, tr, va, te, kind, seeds)
        cm = D.mid.values[va2] < swing.NCORE; pv, va2 = pv[cm], va2[cm]
        sc = np.std(pv) + 1e-9
        base = (1 + np.sign(D.m20.values[te])) / 2
        mv = pd.Series(pv).groupby(D.mid.values[va2]).mean(); dm = pt - D.mid.iloc[te].map(mv).fillna(0).values
        adj = np.clip(dm / sc / 2, -1, 1)
        d = D.iloc[te][['day', 'mid', 'vol', 'nxt', 'cost']].copy()
        d['ai'] = np.clip(base + .5 * adj, -1, 1.5); d['rule'] = base
        out.append(d); print(yr, flush=True)
    return pd.concat(out)


def book(d, col, band):
    """Carnet en dollars (capital fixe = 1) : renvoie le gain par jour et les frais."""
    g = []
    for mid, x in d.sort_values('day').groupby('mid'):
        held = 0.0
        r = np.expm1(x.nxt.values * x.vol.values)  # rendement simple du lendemain
        tgt = x[col].values * RISK / x.vol.values
        cost = x.cost.values / 2
        pnl = np.zeros(len(x)); fee = np.zeros(len(x))
        for i in range(len(x)):
            t = tgt[i]
            flip = np.sign(t) != np.sign(held)
            if flip or abs(t - held) > band * max(abs(t), 1e-12):
                fee[i] = abs(t - held) * cost[i]; held = t
            pnl[i] = held * r[i] - fee[i]
            held *= 1 + r[i]  # le montant tenu dérive avec le prix
        g.append(pd.DataFrame({'day': x.day.values, 'g': pnl, 'fee': fee}))
    G = pd.concat(g).groupby('day').sum()
    return G.g, G.fee


def sharpe(s):
    return s.mean() / s.std() * np.sqrt(252)


def main():
    d = oos_positions()
    d.to_parquet('/tmp/band_oos.parquet') if os.environ.get('SAVE') else None
    res = {}
    for col, name in [('ai', 'règle + ajustement IA'), ('rule', 'règle seule')]:
        for b in BANDS:
            res[(col, b)] = book(d, col, b)
    print('\nCarnet en dollars, positions hors échantillon 2016–2026 (frais compris) :')
    for (col, b), (g, fee) in res.items():
        y = g.groupby(pd.to_datetime(g.index, unit='s').year).sum()
        late = g[pd.to_datetime(g.index, unit='s').year >= 2022]
        t = (g - res[(col, 0)][0]); t = t.mean() / t.std() * np.sqrt(len(t)) if b else float('nan')
        print(f'  {"IA" if col == "ai" else "règle":5s} bande {b:4.2f} · Sharpe {sharpe(g):+.2f} (2022–26 {sharpe(late):+.2f}) · années + {(y > 0).sum()}/{len(y)}'
              f' · frais {fee.sum() / g.abs().sum() * 100:4.1f} % des mouvements · frais/an {fee.sum() / len(y) * 1e4:.1f} pb du capital'
              f' · écart vs sans bande t {t:+.2f}')


if __name__ == '__main__':
    main()
