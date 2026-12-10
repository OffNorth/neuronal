"""Entraînement final sur tout l'historique (les 12 derniers mois servent à l'arrêt anticipé et au choix du seuil),
export pour le direct : models/neuronal.npz + models/neuronal.json (+ neuronal-weights.json pour le moteur Rust).   python3 -m neuronal.train"""
import os, time, numpy as np, datetime as dt
from .research import load_all, trade, THR, SEEDS
from . import model, infer

def main():
    S = load_all(); cut = S['ts'].max() - 365 * 86400
    tr = np.where(S['ts'] < cut)[0]; va = np.where(S['ts'] >= cut)[0]
    nets = [model.fit(S, tr, va, seed=s) for s in range(SEEDS)]
    pv = np.mean([model.predict(n, S, va) for n in nets], 0)
    thr = max(THR, key=lambda th: trade(pv, S, va, th)[1].sum()); pos, R = trade(pv, S, va, thr)
    os.makedirs('models', exist_ok=True)
    meta = {'date': dt.date.today().isoformat(), 'threshold': thr, 'examples': int(len(S['y'])),
            'validation': {'trades': int((pos != 0).sum()), 'R_per_trade': float(R[pos != 0].mean()) if (pos != 0).any() else 0.0}}
    infer.export(nets, 'models/neuronal.npz', meta)
    infer.export_json(nets, 'models/neuronal-weights.json', meta)  # pour le moteur Rust
    print(f'modèle exporté · seuil {thr} · validation (12 derniers mois, utilisés pour choisir) : {meta["validation"]}')

if __name__ == '__main__':
    main()
