import numpy as np, pandas as pd, torch, os, tempfile, json
from neuronal import features, model, infer, paper
from neuronal.markets import MARKETS

def fake_bars(n=1500, seed=0):
    rng = np.random.default_rng(seed); t0 = 1_700_000_000 // 3600 * 3600; out = {}
    for k, m in enumerate(MARKETS):
        c = 100 * np.exp(np.cumsum(rng.normal(0, .003, n))); o = np.r_[c[0], c[:-1]]
        out[m] = pd.DataFrame({'t': t0 + np.arange(n) * 3600, 'o': o, 'h': np.maximum(o, c) * 1.001, 'l': np.minimum(o, c) * .999, 'c': c, 'v': rng.uniform(1, 10, n)})
    return out

def test_numpy_egal_pytorch():
    P = features.prepare(fake_bars()); S = features.samples(P, 'btc')
    net = model.Net().eval(); W = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    with torch.no_grad(): a = net(torch.tensor(S['seq']), torch.tensor(S['ctx']), torch.tensor(S['mid'])).numpy()
    b = infer.forward(W, S['seq'], S['ctx'], S['mid'])
    assert np.abs(a - b).max() < 1e-4

def test_pas_de_futur_dans_les_entrees():
    bars = fake_bars(); P = features.prepare(bars); S = features.samples(P, 'eth')
    cut = {m: d[d.t + 3600 <= S['ts'][-5]] for m, d in bars.items()}  # on coupe l'historique à l'instant de l'avant-dernier exemple
    P2 = features.prepare(cut); S2 = features.samples(P2, 'eth', with_target=False)
    i = list(S['ts']).index(S2['ts'][-1])
    assert np.allclose(S['seq'][i], S2['seq'][-1], atol=1e-5) and np.allclose(S['ctx'][i], S2['ctx'][-1], atol=1e-5)

def test_paper_ouvre_puis_ferme(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, 'STATE', str(tmp_path / 'paper.json')); monkeypatch.setattr(paper, 'tg', lambda s: None)
    bars = fake_bars(); net = model.Net().eval(); W = [{k: v.detach().numpy() for k, v in net.state_dict().items()}]
    W[0]['head.3.bias'] = W[0]['head.3.bias'] + 5  # prévision forte → achat partout
    last = int(bars['btc'].t.iloc[-1]) + 3600; slot = last // (4 * 3600) * 4 * 3600
    cut = {m: d[d.t + 3600 <= slot] for m, d in bars.items()}
    paper.step(now=slot + 60, nets=W, meta={'threshold': .1}, bars=cut)
    st = json.load(open(tmp_path / 'paper.json')); assert len(st['open']) == len(MARKETS)
    later = {m: d[d.t + 3600 <= slot + 4 * 3600] for m, d in bars.items()}
    if (later['btc'].t + 3600).max() >= slot + 4 * 3600:
        paper.step(now=slot + 4 * 3600 + 60, nets=W, meta={'threshold': 99}, bars=later)
        st = json.load(open(tmp_path / 'paper.json')); assert len(st['closed']) == len(MARKETS) and len(st['open']) == 0
