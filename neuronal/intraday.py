"""Banc d'essai intraday : effets connus (littérature) testés honnêtement sur bougies 1 h, frais compris.
Les choix (sens, heures) sont faits sur 2009/2012–2021 seulement (« dans l'échantillon ») ; seul 2022–2026 compte (« hors
échantillon »). Chaque trade est mesuré en unités de risque (rendement ÷ volatilité journalière connue la veille) pour que
tous les marchés pèsent pareil. Heures de New York (changement d'heure géré) pour les indices.
  python3 -m neuronal.intraday
"""
import numpy as np, pandas as pd
from .swing import hourly
from .markets import MARKETS

NY = 'America/New_York'
IDX = ['nas100', 'spx', 'dow']; CRYPTO = ['btc', 'eth', 'sol', 'bnb', 'xrp']; FXM = ['eurusd', 'gold', 'silver']
ALL = CRYPTO + IDX + FXM
COST = {m: MARKETS[m][4] for m in ALL}
SPLIT = 2022

def load(m):
    d = hourly(m)
    d = d.drop_duplicates('t').sort_values('t')
    end = pd.to_datetime(d.t + 3600, unit='s', utc=True)  # heure de clôture de la bougie
    s = pd.DataFrame({'c': d.c.values, 'o': d.o.values, 'h': d.h.values, 'l': d.l.values}, index=end)
    s['ny'] = s.index.tz_convert(NY); s['nyd'] = s.ny.dt.date; s['nyh'] = s.ny.dt.hour
    s['ud'] = s.index.date; s['uh'] = s.index.hour
    return s

def daily_vol(s, key, hour):
    """Vol journalière (log) connue avant la journée : clôtures à `hour` (heure du fuseau `key`), ewm 60 j, décalée d'un jour."""
    c = s[s[key + 'h'] == hour].groupby(key + 'd').c.last()
    v = np.log(c).diff().ewm(span=60, min_periods=40).std().shift(1)
    return v

def at(s, key, hour):
    """Prix à l'heure pile `hour` par journée (clôture de la bougie qui finit à cette heure)."""
    return s[s[key + 'h'] == hour].groupby(key + 'd').c.last()

def trades_frame(rows):
    return pd.DataFrame(rows, columns=['day', 'm', 'ret', 'cost', 'vol']).dropna()

# ---------------------------------------------------------------- stratégies (chacune → liste de trades)
def s_intraday_momentum(D):
    """Gao-Han-Li-Zhou (2018) : le sens de (clôture d'hier 16 h → aujourd'hui 10 h) prédit la dernière heure (15 h → 16 h NY)."""
    rows = []
    for m in IDX:
        s = D[m]; p10, p15, p16 = at(s, 'ny', 10), at(s, 'ny', 15), at(s, 'ny', 16); v = daily_vol(s, 'ny', 16)
        df = pd.concat({'p10': p10, 'p15': p15, 'p16': p16, 'v': v}, axis=1).dropna(subset=['p10', 'p15', 'p16'])
        df['prev16'] = p16.shift(1).reindex(df.index)
        df = df.dropna()
        sig = np.sign(np.log(df.p10 / df.prev16)); r = sig * np.log(df.p16 / df.p15)
        rows += [(d, m, x, COST[m], vv) for d, x, vv in zip(df.index, r, df.v)]
    return trades_frame(rows)

def s_overnight(D, side='night'):
    """Indices : acheteur la nuit (16 h → 9 h NY le jour suivant) ou en journée (9 h → 16 h)."""
    rows = []
    for m in IDX:
        s = D[m]; p9, p16, v = at(s, 'ny', 9), at(s, 'ny', 16), daily_vol(s, 'ny', 16)
        df = pd.concat({'p9': p9, 'p16': p16, 'v': v}, axis=1).dropna()
        r = np.log(df.p9 / df.p16.shift(1)) if side == 'night' else np.log(df.p16 / df.p9)
        rows += [(d, m, x, COST[m], vv) for d, x, vv in zip(df.index, r, df.v)]
    return trades_frame(rows)

def s_turn_of_month(D):
    """Indices + or : acheteur de la clôture de l'avant-dernier jour ouvré du mois à celle du 3e jour du mois suivant."""
    rows = []
    for m in IDX + ['gold']:
        s = D[m]; c = at(s, 'ny', 16); v = daily_vol(s, 'ny', 16)
        c.index = pd.to_datetime(c.index); ym = c.index.to_period('M')
        pos = c.groupby(ym).cumcount(); n = c.groupby(ym).transform('size'); back = n - pos  # 1 = dernier jour
        lr = np.log(c).diff().shift(-1)  # rendement du lendemain, attribué au jour de décision
        hold = (back <= 2) | (pos <= 1)  # décision : tenir pendant le jour suivant
        for d in c.index[hold.values]:
            x = lr.get(d)
            if x is not None and np.isfinite(x): rows.append((d.date(), m, x, COST[m] / 4, v.get(d.date())))  # 1 aller-retour / ~4 jours
    return trades_frame(rows)

def s_london_breakout(D):
    """Euro, or, argent : fourchette 00–07 h UTC ; entrée à la clôture de la 1re bougie qui sort (07–15 h), sortie 16 h UTC
    ou à l'autre bord de la fourchette."""
    rows = []
    for m in FXM:
        s = D[m]; v = daily_vol(s, 'u', 16)
        for d, g in s.groupby('ud'):
            asia = g[g.uh.between(1, 7)]; day = g[g.uh.between(8, 16)]
            if len(asia) < 6 or len(day) < 8: continue
            hi, lo = asia.h.max(), asia.l.min(); pos = 0; entry = None
            for _, b in day.iterrows():
                if pos == 0 and b.uh <= 15:
                    if b.c > hi: pos, entry = 1, b.c
                    elif b.c < lo: pos, entry = -1, b.c
                elif pos != 0:
                    stop = lo if pos == 1 else hi
                    if (pos == 1 and b.l <= stop) or (pos == -1 and b.h >= stop): exitp = stop; break
            else:
                exitp = day.c.iloc[-1]
            if pos != 0: rows.append((d, m, pos * np.log(exitp / entry), COST[m], v.get(d)))
    return trades_frame(rows)

def s_shock(D, direction, z=3.0, hold=4):
    """Après une bougie 1 h de plus de z écarts-types : position (direction = -1 retour, +1 suite) pendant `hold` heures."""
    rows = []
    for m in ALL:
        s = D[m]; r = np.log(s.c).diff(); sd = r.ewm(span=24 * 20, min_periods=24 * 5).std().shift(1)
        zz = r / sd; fwd = np.log(s.c.shift(-hold) / s.c); v = daily_vol(s, 'u', 0)
        ev = s.index[(zz.abs() > z).values]
        last = None
        for t in ev:
            if last is not None and t < last + pd.Timedelta(hours=hold): continue  # pas de chevauchement
            x = fwd.get(t)
            if x is None or not np.isfinite(x): continue
            last = t; rows.append((t.date(), m, direction * np.sign(zz[t]) * x, COST[m], v.get(s.ud[t])))
    return trades_frame(rows)

def s_crypto_hours(D, k=3):
    """Crypto : acheteur seulement pendant les k heures UTC les plus favorables (choisies sur 2017–2021, toutes crypto)."""
    R = []
    for m in CRYPTO:
        s = D[m]; r = np.log(s.c).diff()
        R.append(pd.DataFrame({'m': m, 'uh': s.uh, 'r': r, 'y': s.index.year, 'day': s.ud}))
    R = pd.concat(R).dropna()
    best = R[R.y < SPLIT].groupby('uh').r.mean().nlargest(k).index.tolist()
    rows = []
    for m in CRYPTO:
        v = daily_vol(D[m], 'u', 0); g = R[(R.m == m) & R.uh.isin(best)]
        # heures consécutives = un seul aller-retour par bloc ; ici compté un aller-retour par heure (prudent si non contiguës)
        blocks = len(_blocks(best))
        for d, x in g.groupby('day').r.sum().items(): rows.append((d, m, x, COST[m] * blocks, v.get(d)))
    print(f'    heures choisies (UTC, sur 2017–2021) : {sorted(best)}')
    return trades_frame(rows)

def _blocks(hours):
    h = sorted(hours); b = 1
    for a, c in zip(h, h[1:]):
        if c != a + 1: b += 1
    return list(range(b))

def s_gap(D, direction):
    """Indices : grosse nuit (|16 h → 9 h| > 1 écart-type de la vol journalière) → position 10 h → 16 h dans le sens `direction`
    (+1 suite, -1 retour) de la nuit."""
    rows = []
    for m in IDX:
        s = D[m]; p9, p10, p16, v = at(s, 'ny', 9), at(s, 'ny', 10), at(s, 'ny', 16), daily_vol(s, 'ny', 16)
        df = pd.concat({'p9': p9, 'p10': p10, 'p16': p16, 'v': v}, axis=1)
        df['prev'] = df.p16.shift(1); df = df.dropna()
        g = np.log(df.p9 / df.prev); big = g.abs() > df.v
        r = direction * np.sign(g) * np.log(df.p16 / df.p10)
        rows += [(d, m, x, COST[m], vv) for d, x, vv in zip(df.index[big], r[big], df.v[big])]
    return trades_frame(rows)

# ---------------------------------------------------------------- évaluation
def evaluate(name, T):
    T = T.copy(); T['day'] = pd.to_datetime(T.day); T = T[T.vol > 0]
    T['net'] = (T.ret - T.cost) / T.vol; T['gross_bp'] = T.ret * 1e4; T['cost_bp'] = T.cost * 1e4
    T['y'] = T.day.dt.year
    days = pd.date_range(T.day.min(), T.day.max(), freq='B')
    out = {}
    for lab, part in (('dans', T[T.y < SPLIT]), ('hors', T[T.y >= SPLIT])):
        if part.empty: out[lab] = None; continue
        pnl = part.groupby('day').net.sum().reindex(days[(days.year >= SPLIT) if lab == 'hors' else (days.year < SPLIT)], fill_value=0) / T.m.nunique()
        sh = pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0
        yrs = part.groupby('y').net.sum()
        tt = part.net.mean() / part.net.std() * np.sqrt(len(part))
        out[lab] = dict(n=len(part), sharpe=sh, t=tt, gross=part.gross_bp.mean(), cost=part.cost_bp.mean(),
                        yrs=f'{(yrs > 0).sum()}/{len(yrs)}')
    f = lambda o: (f"{o['n']:6d} trades · brut {o['gross']:+6.1f} pb · frais {o['cost']:4.1f} pb · Sharpe {o['sharpe']:+5.2f} · "
                   f"t {o['t']:+5.1f} · années + {o['yrs']}") if o else '—'
    print(f'{name}\n    2009/12–2021 : {f(out["dans"])}\n    2022–2026    : {f(out["hors"])}', flush=True)
    return out

def main():
    D = {m: load(m) for m in ALL}
    res = {}
    print('Intraday — frais compris ; seul « 2022–2026 » (hors échantillon) compte.\n')
    res['momentum intraday (dernière heure, indices)'] = evaluate('1. Momentum intraday : dernière heure dans le sens de la matinée (indices)', s_intraday_momentum(D))
    res['nuit acheteur (indices)'] = evaluate('2a. Acheteur la nuit 16 h → 9 h NY (indices)', s_overnight(D, 'night'))
    res['journée acheteur (indices)'] = evaluate('2b. Acheteur en journée 9 h → 16 h NY (indices) — repère', s_overnight(D, 'day'))
    res['tournant du mois'] = evaluate('3. Tournant du mois (indices + or)', s_turn_of_month(D))
    res['cassure de Londres'] = evaluate('4. Cassure de la fourchette asiatique à Londres (euro, or, argent)', s_london_breakout(D))
    ins = {}
    for dname, dv in (('retour', -1), ('suite', 1)):
        T = s_shock(D, dv); ins[dname] = (T, evaluate(f'5{"ab"[dv > 0]}. Après un choc 1 h > 3σ : {dname} sur 4 h (10 marchés)', T))
    pick = max(ins, key=lambda k: ins[k][1]['dans']['sharpe'])
    print(f'    → sens choisi sur 2009–2021 : {pick}')
    res[f'choc 1 h ({pick})'] = ins[pick][1]
    res['heures crypto'] = evaluate('6. Crypto : acheteur seulement aux 3 meilleures heures UTC', s_crypto_hours(D))
    ins = {}
    for dname, dv in (('suite', 1), ('retour', -1)):
        ins[dname] = evaluate(f'7{"ab"[dv < 0]}. Grosse nuit sur indices : {dname} 10 h → 16 h', s_gap(D, dv))
    pick = max(ins, key=lambda k: ins[k]['dans']['sharpe'])
    print(f'    → sens choisi sur 2012–2021 : {pick}')
    res[f'grosse nuit ({pick})'] = ins[pick]
    print('\nRésumé hors échantillon 2022–2026 (frais compris) :')
    for k, o in res.items():
        h = o['hors']
        print(f'  {k:42s} Sharpe {h["sharpe"]:+5.2f} · t {h["t"]:+5.1f} · années + {h["yrs"]} · {h["n"]} trades')

if __name__ == '__main__':
    main()
