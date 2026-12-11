"""Entraîne la stratégie « règle + ajustement IA » sur tout l'historique et l'exporte pour le moteur Rust.
  Règle : acheteur, à plat quand la tendance 1 mois est baissière → base = (1 + signe(m20)) / 2.
  Ajustement : ensemble de 15 réseaux + arbres (GBM) qui prévoit le mouvement des 5 jours suivants ;
  position = base + 0,5 × ajustement borné, entre −1 et 1,5 (en unités de risque quotidien du marché).
  Validation : les 365 derniers jours (arrêt anticipé des réseaux, échelle des prévisions, biais par marché).
  python3 -m neuronal.swing_train   → models/swing.json   (à relancer chaque mois ou chaque année)"""
import os, json, time, numpy as np
from . import swing
from .markets import MARKETS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'swing.json')
SEEDS, LAMBDA = 15, 0.5

def tree_json(p):
    n = p.nodes
    return {'value': n['value'].tolist(), 'feat': n['feature_idx'].tolist(), 'thr': n['num_threshold'].tolist(),
            'miss_left': n['missing_go_to_left'].astype(int).tolist(), 'left': n['left'].tolist(), 'right': n['right'].tolist(),
            'leaf': n['is_leaf'].astype(int).tolist(), 'cat': n['is_categorical'].astype(int).tolist(),
            'bitset': n['bitset_idx'].tolist(), 'bitsets': p.raw_left_cat_bitsets.astype(np.int64).tolist()}

def gbm_predict(gj, Xm):
    """Relecture des arbres exportés (même logique que le Rust) — sert à vérifier l'export."""
    out = np.full(len(Xm), gj['baseline'])
    for t in gj['trees']:
        for r, x in enumerate(Xm):
            i = 0
            while not t['leaf'][i]:
                v = x[t['feat'][i]]
                if np.isnan(v): left = t['miss_left'][i]
                elif t['cat'][i]:
                    c = int(v); w = t['bitsets'][t['bitset'][i]][c // 32] if 0 <= c < 256 else 0
                    left = (w >> (c % 32)) & 1
                else: left = v <= t['thr'][i]
                i = t['left'][i] if left else t['right'][i]
            out[r] += t['value'][i]
    return out

def mlp_json(f):
    return {k: {'shape': list(v.shape), 'data': v.detach().numpy().astype(float).ravel().tolist()} for k, v in f.net.state_dict().items()}

def fit(D, feats, tr, va):
    """Entraîne réseaux + arbres ; renvoie le modèle exporté (dict)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    Xa = D[feats].fillna(0).values.astype(np.float32); m = D.mid.values; y = D.y.values
    fs = [swing.fit_mlp(Xa[tr], m[tr], y[tr], Xa[va], m[va], y[va], s) for s in range(SEEDS)]
    pa = np.mean([f(Xa[va], m[va]) for f in fs], 0)
    Xm = np.c_[m, Xa]
    g = HistGradientBoostingRegressor(max_iter=300, learning_rate=.03, max_leaf_nodes=15, min_samples_leaf=300,
                                      categorical_features=[0], early_stopping=False, random_state=0)
    g.fit(Xm[np.r_[tr, va]], y[np.r_[tr, va]]); pb = g.predict(Xm[va])
    sa, sb = float(pa.std()), float(pb.std())
    mix = pa / sa + pb / sb
    gj = {'baseline': float(np.ravel(g._baseline_prediction)[0]), 'trees': [tree_json(p[0]) for p in g._predictors]}
    chk = gbm_predict(gj, Xm[va[:300]].astype(np.float64)); assert np.abs(chk - pb[:300]).max() < 1e-6, 'export des arbres faux'
    bias = {int(k): float(v) for k, v in __import__('pandas').Series(mix).groupby(m[va]).mean().items()}
    return {'feats': feats, 'lags': swing.LAGS, 'hz': swing.HZ, 'lambda': LAMBDA, 'sd_mlp': sa, 'sd_gbm': sb,
            'scale': float(mix.std()) + 1e-9, 'bias': [bias.get(k, 0.0) for k in range(len(MARKETS))],
            'mlp': [mlp_json(f) for f in fs], 'gbm': gj}

def main():
    D = swing.build()
    feats = [c for c in D.columns if c.startswith(('m', 'all_', 'vr', 'dd', 'up')) and c != 'mid']
    ok = np.isfinite(D.y.values); last = D.day.max()
    tr = np.where(ok & (D.day.values <= last - 365 * 86400))[0]; va = np.where(ok & (D.day.values > last - 365 * 86400))[0]
    print(f'{len(tr)} lignes d\'entraînement, {len(va)} de validation, dernier jour {time.strftime("%Y-%m-%d", time.gmtime(last))}', flush=True)
    M = fit(D, feats, tr, va)
    M['date'] = time.strftime('%Y-%m-%d', time.gmtime()); M['last_day'] = int(last)
    M['markets'] = sorted(int(k) for k in D.mid.unique())
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(M, open(OUT, 'w'))
    write_fixture(M)
    print(f'modèle écrit : {OUT} ({os.path.getsize(OUT) / 1e6:.1f} Mo) · marchés {[list(MARKETS)[k] for k in M["markets"]]}')


def decide(M, D):
    """Position voulue pour chaque marché à son dernier jour (référence Python du moteur Rust)."""
    import torch
    out = {}
    nets = []
    for w in M['mlp']:
        net = swing.MLP(len(M['feats']), len(MARKETS))
        net.load_state_dict({k: torch.tensor(np.array(v['data'], dtype=np.float32).reshape(v['shape'])) for k, v in w.items()}); net.eval(); nets.append(net)
    for k, g in D.groupby('mid'):
        r = g.iloc[-1]; x = r[M['feats']].astype(float).fillna(0).values.astype(np.float32)
        with torch.no_grad(): pa = float(np.mean([n(torch.tensor(x[None]), torch.tensor([int(k)])).item() for n in nets]))
        pb = float(gbm_predict(M['gbm'], np.r_[k, x.astype(np.float64)][None])[0])
        mix = pa / M['sd_mlp'] + pb / M['sd_gbm']
        adj = np.clip((mix - M['bias'][k]) / M['scale'] / 2, -1, 1)
        base = (1 + np.sign(np.nan_to_num(r.m20))) / 2
        out[int(k)] = {'day': int(r.day), 'x': x.astype(float).tolist(), 'vol': float(r.vol), 'mlp': pa, 'gbm': pb,
                       'pos': float(np.clip(base + M['lambda'] * adj, -1, 1.5))}
    return out

def write_fixture(M, path=os.path.join(os.path.dirname(OUT), '..', 'engine', 'tests', 'swing-fixture.json')):
    """Fausses clôtures journalières (crypto tous les jours, autres en semaine avec trous) → entrées et positions attendues."""
    import pandas as pd
    rng = np.random.default_rng(1); d0 = 1_700_000_000 // 86400 * 86400; dailies = {}
    for k in M['markets']:
        days = np.arange(d0, d0 + 520 * 86400, 86400)
        if k >= 5:
            wd = pd.to_datetime(days, unit='s').dayofweek.values
            days = days[(wd < 5) & (rng.random(len(days)) > .03)]
            if k % 2: days = days[:-1]  # certains marchés s'arrêtent un jour plus tôt
        c = 100 * np.exp(np.cumsum(rng.standard_normal(len(days)) * (.01 + .02 * (k < 5))))
        dailies[k] = pd.DataFrame({'day': days, 'c': c})
    D = swing.assemble(dailies, live=True)
    rows = {int(k): g.tail(40)[['day'] + M['feats']].fillna(0).values.tolist() for k, g in D.groupby('mid')}
    json.dump({'closes': {int(k): {'day': g.day.tolist(), 'c': g.c.tolist()} for k, g in dailies.items()},
               'rows': rows, 'decide': decide(M, D)}, open(path, 'w'))
    print('fixture écrite :', os.path.abspath(path))

if __name__ == '__main__':
    main()
