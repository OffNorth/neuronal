"""Entrées du réseau, identiques à l'entraînement et en direct.
Pour un marché m à l'heure t (clôture de la bougie 1 h qui finit à t, en UTC) :
  - séquence : les SEQ dernières bougies de m (rendement, amplitude, corps, volume), en écarts types du marché ;
  - contexte : rendement 1 h / 4 h / 24 h de chacun des marchés jusqu'à t (dernière clôture connue ≤ t), en écarts types ;
  - heure du jour et jour de semaine (sin / cos) ;
  - le marché lui-même (numéro → apprentissage d'un « profil » par marché).
Cible : rendement de m entre t et t + H heures (dernière clôture ≤ t + H), en écarts types."""
import numpy as np, pandas as pd
from .markets import MARKETS

import os
SEQ, H, VOLWIN = 48, int(os.environ.get('H', 4)), 480  # 48 h d'historique, horizon H heures (4 par défaut ; le moteur Rust suppose 4), volatilité sur ≈ 20 jours de bougies
MK = list(MARKETS)
NSEQ, NCTX = 4, len(MK) * 3 + 4

def prepare(bars):
    """bars : {marché: DataFrame t,o,h,l,c,v (bougies existantes seulement)} → colonnes utiles par marché."""
    out = {}
    for m, d in bars.items():
        d = d.sort_values('t').reset_index(drop=True).copy()
        r = np.log(d.c).diff()
        vol = r.rolling(VOLWIN, min_periods=VOLWIN // 2).std()
        d['r'] = r / vol
        d['rng'] = np.log(d.h / d.l) / vol
        d['body'] = np.log(d.c / d.o) / vol
        lv = np.log1p(d.v)
        d['vz'] = (lv - lv.rolling(VOLWIN, min_periods=VOLWIN // 2).mean()) / (lv.rolling(VOLWIN, min_periods=VOLWIN // 2).std() + 1e-9)
        d['vol'] = vol
        out[m] = d
    return out

def last_close(d, ts):
    """Dernière clôture connue à chaque instant de ts (bougie qui finit à t + 3600 ≤ instant : la bougie de t couvre [t, t+1h))."""
    i = np.searchsorted(d.t.values + 3600, ts, side='right') - 1
    if not len(d): return np.full(len(ts), np.nan), i
    c = np.where(i >= 0, d.c.values[np.clip(i, 0, None)], np.nan)
    return c, i

def context(P, ts):
    """Contexte inter-marchés aux instants ts (fin de bougie) : (len(ts), NCTX)."""
    cols = []
    for m in MK:
        d = P[m]; c0, i = last_close(d, ts)
        vol = np.full(len(ts), np.nan) if not len(d) else np.where(i >= 0, d.vol.values[np.clip(i, 0, None)], np.nan)
        for lag in (1, 4, 24):
            c1, _ = last_close(d, ts - lag * 3600)
            cols.append(np.clip(np.log(c0 / c1) / (vol * np.sqrt(lag)), -6, 6))
    dt_ = pd.to_datetime(ts, unit='s')
    hr = dt_.hour.values / 24 * 2 * np.pi; wd = dt_.dayofweek.values / 7 * 2 * np.pi
    cols += [np.sin(hr), np.cos(hr), np.sin(wd), np.cos(wd)]
    return np.nan_to_num(np.column_stack(cols).astype(np.float32))

def samples(P, m, step_hours=H, with_target=True):
    """Exemples du marché m aux heures multiples de step_hours (fin de bougie). Retourne seq, ctx, mid, y, ts, ret, vol."""
    d = P[m]; end = d.t.values + 3600
    keep = np.where((end % (step_hours * 3600) == 0) & (np.arange(len(d)) >= SEQ) & np.isfinite(d.vol.values))[0]
    feats = d[['r', 'rng', 'body', 'vz']].values.astype(np.float32)
    seq = np.stack([feats[i - SEQ + 1:i + 1] for i in keep]) if len(keep) else np.zeros((0, SEQ, NSEQ), np.float32)
    seq = np.clip(np.nan_to_num(seq), -8, 8)
    ts = end[keep]; ctx = context(P, ts)
    mid = np.full(len(keep), MK.index(m))
    out = dict(seq=seq, ctx=ctx, mid=mid, ts=ts, vol=d.vol.values[keep])
    if with_target:
        c1, j = last_close(d, ts + H * 3600)
        ret = np.log(c1 / d.c.values[keep]); ok = (j > keep)  # au moins une bougie de plus (sinon marché fermé)
        out['ret'] = np.where(ok, ret, np.nan); out['y'] = np.clip(out['ret'] / (d.vol.values[keep] * np.sqrt(H)), -6, 6)
    return out
