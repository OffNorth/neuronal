"""Test honnête de l'IA neuronale : chaque année est jugée par des réseaux entraînés uniquement sur les années d'avant
(et arrêtés sur la dernière année d'avant) ; seuil de décision choisi sur cette même année d'avant ; frais compris.
  python3 -m neuronal.research   → rapport dans data/research.txt
Repères : sens au hasard, toujours acheteur."""
import os, sys, numpy as np, pandas as pd, datetime as dt
from .markets import MARKETS
from .features import prepare, samples, MK, H
from . import model

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
SEEDS = int(os.environ.get('SEEDS', 2))
THR = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]

def load_all():
    bars = {m: pd.read_csv(os.path.join(ROOT, f'{m}-1h.csv.gz')) for m in MARKETS if os.path.exists(os.path.join(ROOT, f'{m}-1h.csv.gz'))}
    missing = [m for m in MARKETS if m not in bars]
    if missing and os.environ.get('PARTIAL') != '1': raise SystemExit(f'historique manquant : {missing} (python3 -m neuronal.history ; PARTIAL=1 pour tester sans eux)')
    for m in missing: bars[m] = pd.DataFrame({c: pd.Series(dtype='int64' if c == 't' else 'float64') for c in 'tohlcv'})  # marché absent : contexte à 0
    P = prepare(bars); parts = [samples(P, m) for m in MK]
    S = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    S['cost'] = np.concatenate([np.full(len(p['ts']), MARKETS[m][4]) for m, p in zip(MK, parts)])
    ok = np.isfinite(S['y']) & np.isfinite(S['ret'])
    return {k: v[ok] for k, v in S.items()}

def trade(pred, S, ix, thr):
    pos = np.sign(pred) * (np.abs(pred) > thr)
    # même risque par trade : gain en écarts types (R) ; et en % du prix
    R = pos * S['y'][ix] - np.abs(pos) * S['cost'][ix] / (S['vol'][ix] * np.sqrt(H))
    return pos, R

def main():
    log = lambda s: print(s, flush=True)
    S = load_all(); year = pd.to_datetime(S['ts'], unit='s').year.values
    log(f'horizon {H} h · {len(S["y"])} exemples · {len(MK)} marchés · {year.min()}–{year.max()}')
    first = int(os.environ.get('FIRST', 2020)); rows = []
    for yr in range(first, year.max() + 1):
        tr = np.where(year < yr - 1)[0]; va = np.where(year == yr - 1)[0]; te = np.where(year == yr)[0]
        nets = [model.fit(S, tr, va, seed=s) for s in range(SEEDS)]
        pv = np.mean([model.predict(n, S, va) for n in nets], 0); pt = np.mean([model.predict(n, S, te) for n in nets], 0)
        thr = max(THR, key=lambda th: trade(pv, S, va, th)[1].sum())
        pos, R = trade(pt, S, te, thr); taken = pos != 0
        corr = np.corrcoef(pt, S['y'][te])[0, 1]
        rows.append(dict(yr=yr, thr=thr, n=int(taken.sum()), R=R[taken], mid=S['mid'][te][taken], corr=corr, all=S['y'][te], te=te, pos=pos))
        log(f'{yr} · seuil {thr:.2f} · {taken.sum():6d} trades · {R[taken].mean() if taken.any() else 0:+.4f} R par trade · '
            f'gagnants {np.mean(R[taken] > 0) if taken.any() else 0:.0%} · somme {R[taken].sum():+.0f} R · corrélation prévision / réalité {corr:+.3f}')
    A = np.concatenate([r['R'] for r in rows]); mid = np.concatenate([r['mid'] for r in rows])
    log(f'\nTOTAL : {len(A)} trades · {A.mean():+.4f} R par trade · t {A.mean() / A.std() * np.sqrt(len(A)):+.1f} · années positives {sum(r["R"].sum() > 0 for r in rows)}/{len(rows)}')
    for k, m in enumerate(MK):
        a = A[mid == k]
        if len(a): log(f'  {m:8s} {len(a):6d} trades · {a.mean():+.4f} R · t {a.mean() / (a.std() + 1e-9) * np.sqrt(len(a)):+.1f}')
    te = np.concatenate([r['te'] for r in rows]); rng = np.random.default_rng(0)
    rnd = [(np.sign(rng.standard_normal(len(te))) * S['y'][te] - S['cost'][te] / (S['vol'][te] * np.sqrt(H))).mean() for _ in range(100)]
    log(f'Repères : sens au hasard {np.mean(rnd):+.4f} R (95 % : {np.percentile(rnd, 2.5):+.4f} à {np.percentile(rnd, 97.5):+.4f}) · '
        f'toujours acheteur {(S["y"][te] - S["cost"][te] / (S["vol"][te] * np.sqrt(H))).mean():+.4f} R')

if __name__ == '__main__':
    main()
