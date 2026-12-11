"""Banc d'essai « swing » : IA sur bougies journalières (clôture à 00 h UTC), entrées de 1 jour à 1 an, prévision du
mouvement des 5 jours suivants. Position chaque jour = prévision (bornée), dimensionnée par la volatilité ; gain mesuré
sur le jour suivant, frais à chaque changement de position. Test année par année (réseaux entraînés sur le passé seul).
Repères : toujours acheteur, tendance 12 mois, tendance 1 mois, sens au hasard.
  python3 -m neuronal.swing      (variables : MODEL=mlp|gbm|lin, FIRST=2016, SEEDS=5, CTX=1)"""
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn
from .markets import MARKETS

ND = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
IDK = os.environ.get('IDK', '/home/user/idk/data/research')
LAGS = [1, 2, 3, 5, 10, 20, 40, 60, 120, 250]
HZ = int(os.environ.get('HZ', 5))

def hourly(m):
    """Bougies 1 h du marché : historique le plus long disponible (idk pour indices / métaux / euro, neuronal sinon)."""
    long = {'nas100': 'usatechidxusd-1h.json', 'spx': 'usa500idxusd-1h.json', 'dow': 'usa30idxusd-1h.json',
            'silver': 'xagusd-1h.json', 'eurusd': 'eurusd-1h.json'}
    if m in long and os.path.exists(os.path.join(IDK, long[m])):
        return pd.DataFrame(json.load(open(os.path.join(IDK, long[m]))), columns=list('tohlcv'))
    if m == 'gold' and os.path.exists(os.path.join(IDK, 'xauusd-5m.json')):
        d = pd.DataFrame(json.load(open(os.path.join(IDK, 'xauusd-5m.json'))), columns=list('tohlcv'))
        d['t'] = d.t // 3600 * 3600
        return d.groupby('t').agg(o=('o', 'first'), h=('h', 'max'), l=('l', 'min'), c=('c', 'last'), v=('v', 'sum')).reset_index()
    p = os.path.join(ND, f'{m}-1h.csv.gz')
    return pd.read_csv(p) if os.path.exists(p) else None

def daily(m):
    d = hourly(m)
    if d is None or not len(d): return None
    d['day'] = (d.t + 3600) // 86400 * 86400  # bougie qui finit à minuit appartient à la veille
    d['day'] = np.where((d.t + 3600) % 86400 == 0, d.day - 86400, d.day)
    g = d.groupby('day').agg(c=('c', 'last'), n=('c', 'size')).reset_index()
    return g[g.n >= 4].reset_index(drop=True)  # au moins 4 heures d'échange ce jour-là

def build():
    dailies = {}
    for k, m in enumerate(MARKETS):
        g = daily(m)
        if g is None: print('absent :', m); continue
        dailies[k] = g
    return assemble(dailies)

def assemble(dailies, live=False):
    """Entrées du modèle à partir des clôtures journalières {numéro de marché: DataFrame(day, c)}."""
    rows = []
    for k, g in dailies.items():
        m = list(MARKETS)[k]
        r = np.log(g.c).diff()
        vol = r.ewm(span=60, min_periods=40).std().shift(0)
        f = {f'm{L}': np.log(g.c / g.c.shift(L)) / (vol * np.sqrt(L)) for L in LAGS}
        f['vr'] = r.ewm(span=10).std() / vol  # volatilité récente / habituelle
        f['dd'] = np.log(g.c / g.c.rolling(250, min_periods=60).max()) / vol
        f['up'] = np.log(g.c / g.c.rolling(250, min_periods=60).min()) / vol
        X = pd.DataFrame(f).clip(-8, 8)
        nxt = r.shift(-1) / vol  # gain du lendemain en écarts types (position prise à la clôture)
        fwd = (np.log(g.c.shift(-HZ) / g.c) / (vol * np.sqrt(HZ))).clip(-6, 6)
        dd = pd.DataFrame({'day': g.day, 'mid': k, 'vol': vol, 'nxt': nxt, 'y': fwd, 'cost': MARKETS[m][4]})
        rows.append(pd.concat([dd, X], axis=1).iloc[60:])
    D = pd.concat(rows, ignore_index=True)
    if os.environ.get('CTX', '1') == '1':  # contexte : tendance moyenne de tous les marchés ce jour-là
        for c in ['m5', 'm20', 'm120']: D['all_' + c] = D.groupby('day')[c].transform('mean')
    if os.environ.get('TARGET') == 'xs': D['y'] = D.y - D.groupby('day').y.transform('mean')  # relatif aux autres marchés
    D['dow'] = pd.to_datetime(D.day, unit='s').dt.dayofweek
    D['year'] = pd.to_datetime(D.day, unit='s').dt.year
    return D.replace([np.inf, -np.inf], np.nan).dropna(subset=['vol'] if live else ['vol', 'nxt']).reset_index(drop=True)

FEATS = None
class MLP(nn.Module):
    def __init__(self, nf, nm):
        super().__init__(); self.emb = nn.Embedding(nm, 4)
        self.net = nn.Sequential(nn.Linear(nf + 4, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, m): return self.net(torch.cat([x, self.emb(m)], 1)).squeeze(-1)

def fit_mlp(X, m, y, Xv, mv, yv, seed):
    torch.manual_seed(seed); net = MLP(X.shape[1], len(MARKETS)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    L = nn.HuberLoss(delta=1.5); T = lambda a: torch.tensor(a, dtype=torch.float32)
    X, y, Xv, yv, m, mv = T(X), T(y), T(Xv), T(yv), torch.tensor(m), torch.tensor(mv)
    best, state, bad = 1e9, None, 0; rng = np.random.default_rng(seed)
    for ep in range(60):
        net.train()
        for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // 256)):
            opt.zero_grad(); l = L(net(X[b], m[b]), y[b]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): lv = L(net(Xv, mv), yv).item()
        if lv < best - 1e-5: best, state, bad = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(state); net.eval()
    f = lambda Z, mm: net(T(Z), torch.tensor(mm)).detach().numpy(); f.net = net
    return f

def fit_pos(X, m, y, Xv, mv, yv, seed):
    """Réseau qui sort directement une position (−1…+1), entraîné à maximiser le ratio gain / risque (pas à prévoir)."""
    torch.manual_seed(seed); net = MLP(X.shape[1], len(MARKETS)); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    X, y, Xv, yv, m, mv = T(X), T(y), T(Xv), T(yv), torch.tensor(m), torch.tensor(mv)
    sh = lambda p, r: (p * r).mean() / ((p * r).std() + 1e-6)
    best, state, bad = -1e9, None, 0; rng = np.random.default_rng(seed)
    for ep in range(60):
        net.train()
        for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // 1024)):
            opt.zero_grad(); l = -sh(torch.tanh(net(X[b], m[b])), y[b]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): lv = sh(torch.tanh(net(Xv, mv)), yv).item()
        if lv > best + 1e-5: best, state, bad = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(state); net.eval()
    return lambda Z, mm: torch.tanh(net(T(Z), torch.tensor(mm))).detach().numpy()

def model_preds(D, tr, va, te, kind, seeds):
    Xa = D[FEATS].fillna(0).values.astype(np.float32); m = D.mid.values; y = D.y.values
    ok = lambda ix: ix[np.isfinite(y[ix])]
    tr, va = ok(tr), ok(va)
    if kind == 'mix':  # ensemble : réseaux + arbres, chaque prévision ramenée à la même échelle
        a = model_preds(D, tr, va, te, 'mlp', seeds); b = model_preds(D, tr, va, te, 'gbm', seeds)
        return a[0] / a[1].std() + b[0] / b[1].std(), a[1] / a[1].std() + b[1] / b[1].std(), a[2]
    if kind == 'gbm':
        from sklearn.ensemble import HistGradientBoostingRegressor
        Xm = np.c_[m, Xa]
        g = HistGradientBoostingRegressor(max_iter=300, learning_rate=.03, max_leaf_nodes=15, min_samples_leaf=300,
                                          categorical_features=[0], early_stopping=False, random_state=0)
        g.fit(Xm[np.r_[tr, va]], y[np.r_[tr, va]]); return g.predict(Xm[te]), g.predict(Xm[va]), va
    if kind == 'lin':
        from sklearn.linear_model import Ridge
        r = Ridge(10.0).fit(Xa[tr], y[tr]); return r.predict(Xa[te]), r.predict(Xa[va]), va
    s0 = int(os.environ.get('SEED0', 0)); fit = fit_pos if kind == 'pos' else fit_mlp
    fs = [fit(Xa[tr], m[tr], y[tr], Xa[va], m[va], y[va], s0 + s) for s in range(seeds)]
    return np.mean([f(Xa[te], m[te]) for f in fs], 0), np.mean([f(Xa[va], m[va]) for f in fs], 0), va

def pnl(D, ix, pos):
    """Gains (en écarts types quotidiens) des positions `pos` tenues sur les lignes ix, frais aux changements."""
    d = D.iloc[ix].assign(pos=pos).sort_values(['mid', 'day'])
    chg = d.groupby('mid').pos.diff().abs().fillna(d.pos.abs())
    d['g'] = d.pos * d.nxt - chg * d.cost / 2 / d.vol
    return d

def sharpe(d):
    port = d.groupby('day').g.sum() / np.sqrt(d.groupby('day').size())  # même risque par marché
    return port.mean() / port.std() * np.sqrt(252) if port.std() > 0 else 0, port

def main():
    global FEATS
    D = build(); FEATS = [c for c in D.columns if c.startswith(('m', 'all_', 'vr', 'dd', 'up')) and c != 'mid']
    kind = os.environ.get('MODEL', 'mlp'); seeds = int(os.environ.get('SEEDS', 5)); first = int(os.environ.get('FIRST', 2016))
    print(f'{len(D)} jours-marchés · {D.mid.nunique()} marchés · {D.year.min()}–{D.year.max()} · modèle {kind} · horizon {HZ} j', flush=True)
    res = {k: [] for k in ['IA', 'IA + tendance 1 mois', 'règle + ajustement IA', 'règle + ajustement IA ×1', 'placebo (ajustement mélangé)', 'acheteur + tendance 1 mois', 'acheteur', 'tendance 12 mois', 'tendance 1 mois', 'hasard']}
    for yr in range(first, D.year.max() + 1):
        tr = np.where(D.year < yr - 1)[0]; va = np.where(D.year == yr - 1)[0]; te = np.where(D.year == yr)[0]
        pt, pv, va2 = model_preds(D, tr, va, te, kind, seeds)
        sc = np.std(pv) + 1e-9  # position = prévision / dispersion sur l'année d'avant, bornée à ±1
        pa = pt if kind == 'pos' else np.clip(pt / sc / 2, -1, 1); res['IA'].append(pnl(D, te, pa))
        base = (1 + np.sign(D.m20.values[te])) / 2
        mv = pd.Series(pv).groupby(D.mid.values[va2]).mean(); dm = pt - D.mid.iloc[te].map(mv).fillna(0).values  # sans le biais acheteur
        adj = np.clip(dm / sc / 2, -1, 1)
        res['règle + ajustement IA'].append(pnl(D, te, np.clip(base + 0.5 * adj, -1, 1.5)))
        res['règle + ajustement IA ×1'].append(pnl(D, te, np.clip(base + adj, -1, 2)))
        noise = np.random.default_rng(yr + 7).permutation(adj)  # placebo : mêmes ajustements, mélangés au hasard
        res['placebo (ajustement mélangé)'].append(pnl(D, te, np.clip(base + 0.5 * noise, -1, 1.5)))
        res['IA + tendance 1 mois'].append(pnl(D, te, (pa + np.sign(D.m20.values[te])) / 2))
        res['acheteur + tendance 1 mois'].append(pnl(D, te, (1 + np.sign(D.m20.values[te])) / 2))
        res['acheteur'].append(pnl(D, te, np.ones(len(te))))
        res['tendance 12 mois'].append(pnl(D, te, np.sign(D.m250.values[te]).astype(float)))
        res['tendance 1 mois'].append(pnl(D, te, np.sign(D.m20.values[te]).astype(float)))
        res['hasard'].append(pnl(D, te, np.sign(np.random.default_rng(yr).standard_normal(len(te)))))
        s = {k: sharpe(v[-1])[0] for k, v in res.items()}
        print(f'{yr} · ' + ' · '.join(f'{k} {v:+.2f}' for k, v in s.items()), flush=True)
    print('\nRatio de Sharpe annuel du portefeuille (même risque par marché, frais compris), toutes années :')
    for k, v in res.items():
        d = pd.concat(v); s, port = sharpe(d)
        yrs = port.groupby(pd.to_datetime(port.index, unit='s').year).sum()
        print(f'  {k:27s} {s:+.2f} · années positives {(yrs > 0).sum()}/{len(yrs)}')
    a = sharpe(pd.concat(res['règle + ajustement IA']))[1]; b = sharpe(pd.concat(res['acheteur + tendance 1 mois']))[1]
    df = (a / a.std() - b / b.std()).dropna()
    print(f'Écart ajustement IA − règle seule : t = {df.mean() / df.std() * np.sqrt(len(df)):+.2f} (au-delà de +2 : probablement réel)')
    d = pd.concat(res['IA']); print('IA par marché (Sharpe) :')
    for k, m in enumerate(MARKETS):
        x = d[d.mid == k].g
        if len(x): print(f'  {m:8s} {x.mean() / x.std() * np.sqrt(252):+.2f}')

if __name__ == '__main__':
    main()
