"""Réseau de neurones : GRU (mémoire) sur les 48 dernières heures + contexte inter-marchés + profil du marché → prévision du
mouvement des 4 heures suivantes (en écarts types). Entraînement en PyTorch ; en direct, src en numpy pur (neuronal/infer.py)."""
import numpy as np, torch, torch.nn as nn
from .features import NSEQ, NCTX, MK

class Net(nn.Module):
    def __init__(self, hid=64, emb=8):
        super().__init__()
        self.gru = nn.GRU(NSEQ, hid, batch_first=True)
        self.emb = nn.Embedding(len(MK), emb)
        self.ctx = nn.Sequential(nn.Linear(NCTX, hid), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hid * 2 + emb, hid), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hid, 1))
    def forward(self, seq, ctx, mid):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[0], self.ctx(ctx), self.emb(mid)], 1)).squeeze(-1)

def fit(S, idx, val, seed=0, epochs=25, log=None):
    """S : dict concaténé (seq, ctx, mid, y) ; idx / val : index d'entraînement / de validation (arrêt anticipé)."""
    torch.manual_seed(seed); np.random.seed(seed)
    T = lambda ix: (torch.tensor(S['seq'][ix]), torch.tensor(S['ctx'][ix]), torch.tensor(S['mid'][ix]))
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); loss = nn.HuberLoss(delta=1.5)
    yv = torch.tensor(S['y'][val], dtype=torch.float32); tv = T(val); best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); perm = np.random.default_rng(seed * 1000 + ep).permutation(idx)
        for k in range(0, len(perm), 512):
            b = perm[k:k + 512]; opt.zero_grad()
            l = loss(net(*T(b)), torch.tensor(S['y'][b], dtype=torch.float32)); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): lv = loss(net(*tv), yv).item()
        if log: log(f'    époque {ep + 1} : validation {lv:.4f}')
        if lv < best - 1e-5: best, state, bad = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(state); net.eval()
    return net

def predict(net, S, ix):
    out = []
    with torch.no_grad():
        for k in range(0, len(ix), 4096):
            b = ix[k:k + 4096]
            out.append(net(torch.tensor(S['seq'][b]), torch.tensor(S['ctx'][b]), torch.tensor(S['mid'][b])).numpy())
    return np.concatenate(out) if out else np.zeros(0)
