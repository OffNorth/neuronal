"""Fichier de référence pour le test Rust (engine/tests/parity.rs) : bougies fictives (avec trous le week-end pour les
marchés non crypto), poids de 2 réseaux au hasard, et les entrées / prévisions calculées par Python.
  python3 -m neuronal.parity   → engine/tests/fixture.json"""
import json, os, numpy as np, pandas as pd, torch
from . import features, infer, model
from .markets import MARKETS

def bars(n=800, seed=1):
    rng = np.random.default_rng(seed); t0 = 1_700_000_000 // 3600 * 3600; out = {}
    for k, (m, spec) in enumerate(MARKETS.items()):
        c = np.round(100 * (k + 1) * np.exp(np.cumsum(rng.normal(0, .004, n))), 6); o = np.r_[c[0], c[:-1]]
        d = pd.DataFrame({'t': t0 + np.arange(n) * 3600, 'o': o, 'h': np.round(np.maximum(o, c) * 1.002, 6),
                          'l': np.round(np.minimum(o, c) * .998, 6), 'c': c, 'v': np.round(rng.uniform(1, 50, n), 3)})
        if spec[0] != 'binance':  # marché fermé le samedi et des heures au hasard
            wd = pd.to_datetime(d.t, unit='s').dt.dayofweek
            d = d[(wd != 5) & (rng.uniform(size=n) > .03)]
        out[m] = d.reset_index(drop=True)
    return out

def main():
    torch.manual_seed(3); B = bars(); P = features.prepare(B)
    nets = [{k: v.detach().numpy() for k, v in model.Net().eval().state_dict().items()} for _ in range(2)]
    cases = []
    for mi, m in enumerate(features.MK):
        S = features.samples(P, m, with_target=False)
        for j in range(0, len(S['ts']), 7)[-6:]:
            pred = float(infer.predict(nets, S['seq'][j:j + 1], S['ctx'][j:j + 1], S['mid'][j:j + 1])[0])
            cases.append({'market': m, 'slot': int(S['ts'][j]), 'pred': pred, 'vol': float(S['vol'][j]),
                          'ctx': [float(x) for x in S['ctx'][j]], 'seq_last': [float(x) for x in S['seq'][j][-1]]})
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'engine', 'tests')
    tmp = os.path.join(root, 'weights.json'); infer.export_json(nets, tmp, {'threshold': .2, 'date': 'test'})
    fx = {'bars': {m: {c: d[c].tolist() for c in 'tohlcv'} for m, d in B.items()}, 'cases': cases,
          'weights': json.load(open(tmp))}
    os.remove(tmp)
    json.dump(fx, open(os.path.join(root, 'fixture.json'), 'w'), separators=(',', ':'))
    print(len(cases), 'cas de test écrits')

if __name__ == '__main__':
    main()
