"""Réseau en numpy pur (pas besoin de PyTorch en direct) : mêmes calculs que neuronal/model.py, poids lus dans models/neuronal.npz."""
import json, os, numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
sig = lambda x: 1 / (1 + np.exp(-x))

def export(nets, path, meta):
    """Poids des réseaux PyTorch (un par tirage) → npz + meta.json."""
    arrs = {}
    for k, n in enumerate(nets):
        for name, v in n.state_dict().items(): arrs[f'{k}|{name}'] = v.detach().numpy()
    np.savez_compressed(path, **arrs)
    json.dump({**meta, 'nets': len(nets)}, open(path.replace('.npz', '.json'), 'w'), indent=1, ensure_ascii=False)

def export_json(nets, path, meta):
    """Mêmes poids au format JSON, lus par le moteur Rust (engine/)."""
    out = {'threshold': float(meta['threshold']), 'date': str(meta.get('date', '')), 'nets': []}
    for n in nets:
        W = n.state_dict() if hasattr(n, 'state_dict') else n
        out['nets'].append({k: {'shape': list(v.shape), 'data': [float(x) for x in np.asarray(v, np.float32).ravel()]}
                            for k, v in W.items()})
    json.dump(out, open(path, 'w'))

def load(path=os.path.join(ROOT, 'neuronal.npz')):
    z = np.load(path); meta = json.load(open(path.replace('.npz', '.json')))
    nets = [{name.split('|', 1)[1]: z[name] for name in z.files if name.startswith(f'{k}|')} for k in range(meta['nets'])]
    return nets, meta

def gru_last(W, seq):
    """seq : (n, T, f) → dernier état caché (n, hid) ; équations de torch.nn.GRU (portes r, z, n)."""
    Wi, Wh, bi, bh = W['gru.weight_ih_l0'], W['gru.weight_hh_l0'], W['gru.bias_ih_l0'], W['gru.bias_hh_l0']
    hid = Wh.shape[1]; h = np.zeros((seq.shape[0], hid), np.float32)
    for t in range(seq.shape[1]):
        gi = seq[:, t] @ Wi.T + bi; gh = h @ Wh.T + bh
        r = sig(gi[:, :hid] + gh[:, :hid]); z = sig(gi[:, hid:2 * hid] + gh[:, hid:2 * hid])
        n = np.tanh(gi[:, 2 * hid:] + r * gh[:, 2 * hid:]); h = (1 - z) * n + z * h
    return h

def forward(W, seq, ctx, mid):
    h = gru_last(W, seq)
    c = np.maximum(ctx @ W['ctx.0.weight'].T + W['ctx.0.bias'], 0)
    x = np.concatenate([h, c, W['emb.weight'][mid]], 1)
    x = np.maximum(x @ W['head.0.weight'].T + W['head.0.bias'], 0)
    return (x @ W['head.3.weight'].T + W['head.3.bias'])[:, 0]

def predict(nets, seq, ctx, mid):
    return np.mean([forward(W, seq, ctx, mid) for W in nets], 0)
