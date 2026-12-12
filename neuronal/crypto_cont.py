"""Crypto en continu (demande de l'utilisateur, 12/12/2026) : décider chaque heure au lieu d'une fois par jour à 00 h UTC.

Banc d'essai frais compris sur les 5 cryptos (bougies 1 h Binance, data/*-1h.csv.gz). Position = poids w (unités de risque)
× vol cible / vol estimée, même risque par crypto ; frais = |variation de position| × coût/2 (coût aller-retour du moteur).
Réglages choisis sur 2018–2021, jugés sur 2022–2026 (hors échantillon).

  python3 -m neuronal.crypto_cont
"""
import numpy as np, pandas as pd, itertools

COST = {'btc': .0010, 'eth': .0010, 'sol': .0012, 'bnb': .0012, 'xrp': .0012}  # aller-retour, comme engine/src/markets.rs
TV = .02  # vol quotidienne visée par unité de risque (2 %)


def load():
    C = {}
    for m in COST:
        d = pd.read_csv(f'data/{m}-1h.csv.gz')
        C[m] = pd.Series(d.c.values, index=pd.to_datetime(d.t, unit='s', utc=True))
    P = pd.DataFrame(C).sort_index()
    P = P[~P.index.duplicated()].asfreq('1h').ffill(limit=3)
    return P[P.index >= '2018-01-01']


def vol_daily(P):
    r = np.log(P).diff()
    return (r.ewm(span=24 * 20, min_periods=24 * 10).std() * np.sqrt(24)).clip(lower=.005)


def run(P, W, band=0.0, every=1, name=''):
    """W : poids voulu chaque heure (DataFrame, NaN = garder). every : décision toutes les `every` heures. band : on ne
    retouche la position que si l'écart relatif à la cible dépasse band (moins de frais)."""
    V = vol_daily(P)
    R = P.pct_change().shift(-1).fillna(0)  # rendement de l'heure suivante
    tgt = (W * TV / V).clip(-3, 3)
    pos = np.zeros(P.shape[1]); pnl = np.zeros(len(P)); fee = np.zeros(len(P)); turn = 0.0
    T = tgt.values; Rv = R.values; cost = np.array([COST[m] for m in P.columns]) / 2
    for i in range(len(P)):
        if i % every == 0:
            t = np.nan_to_num(T[i], nan=0.0)
            move = np.abs(t - pos) > band * np.maximum(np.abs(t), .05)
            new = np.where(move, t, pos)
            f = np.abs(new - pos) * cost
            fee[i] = f.sum(); turn += np.abs(new - pos).sum(); pos = new
        pnl[i] = (pos * Rv[i]).sum() / P.shape[1] - fee[i] / P.shape[1]
    s = pd.Series(pnl, index=P.index)
    return s, pd.Series(fee / P.shape[1], index=P.index), turn / P.shape[1] / (len(P) / 24 / 365)


def stats(s, fee):
    d = s.resample('1D').sum()
    out = {}
    for lab, a, b in [('2018–21', '2018', '2021'), ('2022–26', '2022', '2026')]:
        x = d[a:b]
        y = x.groupby(x.index.year).sum()
        out[lab] = (x.mean() / x.std() * np.sqrt(365), x.sum(), (y > 0).sum(), len(y), fee[a:b].sum())
    return out


def line(name, s, fee, turn):
    o = stats(s, fee)
    a, b = o['2018–21'], o['2022–26']
    return (f'{name:44s} 2018–21 Sharpe {a[0]:+.2f} ({a[2]}/{a[3]} ans) | 2022–26 Sharpe {b[0]:+.2f} · total {b[1]*100:+6.0f} % '
            f'· frais {b[4]*100:4.0f} % · années + {b[2]}/{b[3]} · rotation {turn:5.0f}×/an')


def main():
    P = load()
    lp = np.log(P)
    ret = lambda h: lp - lp.shift(h)
    hour = P.index.hour
    res = []

    def go(name, W, **k):
        s, fee, turn = run(P, W, **k)
        res.append((name, s, fee, turn)); print(line(name, s, fee, turn), flush=True)

    go('Acheteur toujours', pd.DataFrame(1.0, P.index, P.columns), every=24)
    # 1) La règle actuelle : acheteur si hausse sur 20 jours, décidée à 00 h UTC
    W0 = (ret(480) > 0).astype(float); W0[np.array(hour != 0)] = np.nan
    go('Règle 20 j, 1 fois/jour à 00 h UTC (actuel)', W0.ffill())
    # 2) La même règle décidée chaque heure (fenêtre glissante de 480 h)
    W1 = (ret(480) > 0).astype(float)
    for band in (0, .25, .5):
        go(f'Règle 20 j, chaque heure, bande {band:.2f}', W1, band=band)
    # 3) Tendances plus courtes, long seulement ou long/short, chaque heure ; réglage choisi sur 2018–21
    cand = []
    for hs in [(24, 72, 168, 480), (72, 168, 480), (168, 480), (24, 72), (72, 168), (12, 24, 48)]:
        sig = sum(np.sign(ret(h)) for h in hs) / len(hs)
        for ls, band in itertools.product((False, True), (0, .25, .5)):
            W = sig if ls else sig.clip(lower=0)
            s, fee, turn = run(P, W, band=band)
            cand.append((stats(s, fee)['2018–21'][0], f'Tendance {"/".join(f"{h}h" for h in hs)} {"L/S" if ls else "long"} b{band}', s, fee, turn))
    cand.sort(key=lambda x: -x[0])
    print('\n3 meilleurs réglages « tendances courtes » choisis sur 2018–21 :')
    for c in cand[:3]:
        print(line(c[1], c[2], c[3], c[4]))
    # 4) Croisements de moyennes (heures)
    cand2 = []
    for f, sl in [(12, 48), (24, 96), (48, 192), (96, 384), (168, 672)]:
        ef, es = lp.ewm(span=f).mean(), lp.ewm(span=sl).mean()
        for band in (0, .25, .5):
            W = (ef > es).astype(float)
            s, fee, turn = run(P, W, band=band)
            cand2.append((stats(s, fee)['2018–21'][0], f'Moyennes {f}h/{sl}h long b{band}', s, fee, turn))
    cand2.sort(key=lambda x: -x[0])
    print('\n3 meilleurs croisements de moyennes choisis sur 2018–21 :')
    for c in cand2[:3]:
        print(line(c[1], c[2], c[3], c[4]))


if __name__ == '__main__' and __import__('sys').argv[-1] not in ('more', 'more2'):
    main()


def run_hybrid(P, sig, size_hour=0):
    """Sens décidé chaque heure (sig ∈ {0,1} ou [−1,1]), taille (vol) recalculée seulement à size_hour UTC ou quand le sens change."""
    V = vol_daily(P).values
    R = P.pct_change().shift(-1).fillna(0).values
    S = np.nan_to_num(sig.values)
    hr = P.index.hour.values
    cost = np.array([COST[m] for m in P.columns]) / 2
    n = P.shape[1]
    pos = np.zeros(n); size = np.zeros(n); last = np.zeros(n)
    pnl = np.zeros(len(P)); fee = np.zeros(len(P)); turn = 0.0
    for i in range(len(P)):
        refresh = (hr[i] == size_hour) | (S[i] != last)
        size = np.where(refresh, np.clip(TV / np.nan_to_num(V[i], nan=1.0), 0, 3), size)
        new = S[i] * size
        f = np.abs(new - pos) * cost
        fee[i] = f.sum() / n; turn += np.abs(new - pos).sum(); pos = new; last = S[i]
        pnl[i] = (pos * R[i]).sum() / n - fee[i]
    return pd.Series(pnl, P.index), pd.Series(fee, P.index), turn / n / (len(P) / 24 / 365)


def diff_t(a, b, start='2022'):
    d = (a - b).resample('1D').sum()[start:]
    return d.mean() / d.std() * np.sqrt(len(d))


def more():
    P = load(); lp = np.log(P); ret = lambda h: lp - lp.shift(h)
    hour = np.array(P.index.hour)
    base, bf, bt = None, None, None
    print('Règle 20 j décidée une fois par jour, selon l\'heure UTC de décision (2022–26) :')
    sh = []
    for h in range(24):
        W = (ret(480) > 0).astype(float); W[hour != h] = np.nan
        s, fee, turn = run(P, W.ffill())
        o = stats(s, fee)['2022–26']; sh.append(o[0])
        if h == 0: base, bf, bt = s, fee, turn
    print('  ' + ' '.join(f'{h}h:{v:+.2f}' for h, v in enumerate(sh)))
    print(f'  moyenne {np.mean(sh):+.2f} · min {min(sh):+.2f} · max {max(sh):+.2f} · 00 h UTC {sh[0]:+.2f}\n')
    rows = [('Règle 20 j, 1 fois/jour à 00 h (actuel)', base, bf, bt)]
    rows.append(('Règle 20 j, sens chaque heure, taille/jour', *run_hybrid(P, (ret(480) > 0).astype(float))))
    sig = (np.sign(ret(168)) + np.sign(ret(480))) / 2
    rows.append(('Tendance 168h/480h, sens chaque heure, taille/jour', *run_hybrid(P, sig.clip(lower=0))))
    lpe = lambda a, b: (lp.ewm(span=a).mean() > lp.ewm(span=b).mean()).astype(float)
    rows.append(('Moyennes 96h/384h, sens chaque heure, taille/jour', *run_hybrid(P, lpe(96, 384))))
    rows.append(('Moyennes 24h/96h, sens chaque heure, taille/jour', *run_hybrid(P, lpe(24, 96))))
    s, f, t = run(P, (ret(480) > 0).astype(float), band=1.0); rows.append(('Règle 20 j, chaque heure, bande 1,0', s, f, t))
    for name, s, f, t in rows:
        print(line(name, s, f, t) + f' · écart vs actuel t {diff_t(s, base):+.2f}')


if __name__ == '__main__' and __import__('sys').argv[-1] == 'more':
    more()


def maxdd(s, start='2022'):
    e = s[start:].cumsum()
    return (e - e.cummax()).min()


def more2():
    P = load(); lp = np.log(P); ret = lambda h: lp - lp.shift(h)
    hour = np.array(P.index.hour)
    W0 = (ret(480) > 0).astype(float); W0[hour != 0] = np.nan
    base, bf, bt = run(P, W0.ffill())
    tr = (ret(480) > 0).astype(float).rolling(24, min_periods=1).mean()  # 24 tranches : une décision par heure, chacune gardée 24 h
    rows = [('Règle 20 j, 1 fois/jour à 00 h (actuel)', base, bf, bt)]
    for band in (.25, .5):
        rows.append((f'Règle 20 j en 24 tranches (chaque heure), b{band}', *run(P, tr, band=band)))
    ema = (lp.ewm(span=96).mean() > lp.ewm(span=384).mean()).astype(float)
    rows.append(('Moyennes 96h/384h chaque heure, taille/jour', *run_hybrid(P, ema)))
    rows.append(('Moyennes 96h/384h en 24 tranches, b0.25', *run(P, ema.rolling(24, min_periods=1).mean(), band=.25)))
    mix = (tr + ema) / 2
    rows.append(('½ règle 24 tranches + ½ moyennes 96/384, b0.25', *run(P, mix, band=.25)))
    for name, s, f, t in rows:
        print(line(name, s, f, t) + f' · écart t {diff_t(s, base):+.2f} · baisse max 22–26 {maxdd(s)*100:.0f} %')
    # krachs : pertes sur les fenêtres de krach (somme des rendements de la stratégie)
    print('\nPerte pendant les krachs (stratégie, en % du capital) :')
    K = [('LUNA mai 2022', '2022-05-05', '2022-05-15'), ('FTX nov. 2022', '2022-11-06', '2022-11-12'), ('août 2024', '2024-08-01', '2024-08-07'),
         ('oct. 2025', '2025-10-09', '2025-10-12')]
    for name, s, f, t in rows:
        print(f'  {name:48s} ' + ' · '.join(f'{k}: {s[a:b].sum()*100:+.1f}' for k, a, b in K))


if __name__ == '__main__' and __import__('sys').argv[-1] == 'more2':
    more2()
