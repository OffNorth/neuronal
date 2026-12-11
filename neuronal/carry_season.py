"""Stratégies journalières / mensuelles qui ne ressemblent pas à la tendance : carry sur devises et saisonnalités.
Frais compris. Rien n'est réglé sur les données : paramètres classiques de la littérature, fixés à l'avance.
Comparaison avec la stratégie en place (règle « acheteur + tendance 1 mois », proxy de l'IA) : corrélation et
Sharpe du mélange à risque égal, 2016–2026.
  python3 -m neuronal.carry_season
Données : taux directeurs BIS (data/bis/*.csv), clôtures journalières Yahoo (data/yahoo/)."""
import os, json, numpy as np, pandas as pd
from . import extra

ND = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
# devise : (ticker Yahoo, inversé ?, code BIS, frais aller-retour)
FX = {'EUR': ('EURUSD=X', False, 'XM', 2e-4), 'GBP': ('GBPUSD=X', False, 'GB', 2e-4), 'JPY': ('USDJPY=X', True, 'JP', 2e-4),
      'CHF': ('USDCHF=X', True, 'CH', 2e-4), 'CAD': ('USDCAD=X', True, 'CA', 2e-4), 'AUD': ('AUDUSD=X', False, 'AU', 3e-4),
      'NZD': ('NZDUSD=X', False, 'NZ', 3e-4), 'MXN': ('USDMXN=X', True, 'MX', 8e-4)}
MARKUP = 0.005  # surcoût annuel des swaps chez un courtier particulier (par unité d'exposition brute)

def yahoo(t):
    r = extra.load(t)
    if not r: return None
    s = pd.Series([c for _, c in r], index=pd.to_datetime([d for d, _ in r], unit='s').normalize(), dtype=float)
    return s[~s.index.duplicated(keep='last')].sort_index().replace(0, np.nan).dropna()

def bis(code):
    d = pd.read_csv(os.path.join(ND, 'bis', f'{code}.csv'), usecols=['TIME_PERIOD', 'OBS_VALUE'])
    return pd.Series(d.OBS_VALUE.values, index=pd.to_datetime(d.TIME_PERIOD)).dropna().sort_index()

def clean_ret(s):
    """Rendements log ; pics isolés (aller-retour > 6 % en 2 jours, données Yahoo erronées) mis à zéro."""
    r = np.log(s).diff()
    spike = (r.abs() > 0.06) & (r.shift(-1).abs() > 0.06) & (np.sign(r) != np.sign(r.shift(-1)))
    r[spike | spike.shift(1, fill_value=False)] = 0.0
    return r

def stats(p, per=252):
    p = p.dropna()
    sh = p.mean() / p.std() * np.sqrt(per) if p.std() > 0 else 0
    t = p.mean() / p.std() * np.sqrt(len(p)) if p.std() > 0 else 0
    yrs = p.groupby(p.index.year).sum()
    return sh, t, f'{(yrs > 0).sum()}/{len(yrs)}'

def line(name, p, per=252, ref=None):
    out = [f'{name}']
    for lab, part in (('toutes', p), ('≤2015', p[p.index.year <= 2015]), ('2016–26', p[p.index.year >= 2016])):
        if part.dropna().empty: continue
        sh, t, y = stats(part, per); out.append(f'{lab} {sh:+.2f} (t {t:+.1f}, {y})')
    if ref is not None:
        a = p[p.index.year >= 2016]; b = ref.reindex(a.index).fillna(0)
        if per == 12: b = ref.resample('ME').sum().reindex(a.index).fillna(0)
        c = np.corrcoef(a.fillna(0), b)[0, 1]
        mix = a.fillna(0) / a.std() + b / b.std(); out.append(f'corrélation {c:+.2f} · mélange {stats(mix, per)[0]:+.2f}')
    print('  ' + ' · '.join(out), flush=True)
    return p

# ---------------------------------------------------------------- carry
def fx_panel():
    idx = None; R = {}; I = {}
    us = bis('US')
    for c, (tk, inv, code, _) in FX.items():
        s = yahoo(tk); s = 1 / s if inv else s
        R[c] = clean_ret(s); I[c] = bis(code)
    days = pd.bdate_range(max(r.first_valid_index() for r in R.values()), min(r.last_valid_index() for r in R.values()))
    ret = pd.DataFrame({c: R[c].reindex(days).fillna(0) for c in FX})
    rate = pd.DataFrame({c: I[c].reindex(I[c].index.union(days)).ffill().reindex(days) for c in FX})
    usr = us.reindex(us.index.union(days)).ffill().reindex(days)
    diff = rate.sub(usr, axis=0) / 100  # écart de taux annuel avec le dollar
    gap = pd.Series(days, index=days).diff().dt.days.fillna(1).values
    excess = ret + diff.shift(1).mul(gap / 365, axis=0)  # rendement en dollars : change + portage
    excess['USD'] = 0.0; diff['USD'] = 0.0
    return excess, diff, ret

def monthly_weights(score, vol, k=3):
    """Fin de mois : acheteur des k meilleurs scores, vendeur des k pires, poids ∝ 1/vol, brut = 1 ; tenu le mois suivant."""
    ends = score.groupby(score.index.to_period('M')).tail(1).index
    W = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for d in ends:
        s = score.loc[d].dropna()
        if len(s) < 2 * k: continue
        r = s.rank(); w = pd.Series(0.0, index=score.columns)
        w[r.index[r > len(s) - k]] = 1; w[r.index[r <= k]] = -1
        w = w / vol.loc[d].replace(0, np.nan).fillna(vol.loc[d].mean())
        W.loc[d] = w / w.abs().sum()
    return W.ffill().shift(1).fillna(0)  # décidé à la clôture, appliqué dès le lendemain

def run_book(W, excess, costs, markup=True):
    g = (W * excess).sum(axis=1)
    turn = W.diff().abs().fillna(W.abs())
    g -= (turn * pd.Series(costs)).sum(axis=1) / 2 * 2  # aller-retour complet par unité tournée (prudent)
    if markup: g -= W.abs().sum(axis=1) * MARKUP / 252
    return g

# ---------------------------------------------------------------- saisonnalités
def all_yahoo():
    out = {}
    skip = {'^TNX', '^IRX', '^FVX', '^VIX'}
    for t in extra.MACRO + extra.EXTRA + ['EURUSD=X']:
        if t in skip: continue
        s = yahoo(t)
        if s is not None and len(s) > 1500: out[t] = s
    return out

def cost_of(t):
    return 0.002 if t.endswith('-USD') else 0.0003 if t.endswith('=X') else 0.0006

def same_month(series, min_years=5, max_years=20, q=0.2):
    """Heston-Sadka : le rendement du même mois calendaire les années passées prédit celui de ce mois-ci."""
    M = pd.DataFrame({t: np.log(s.resample('ME').last()).diff() for t, s in series.items()})
    vol = M.rolling(36, min_periods=24).std().shift(1)
    rows = []
    for d in M.index:
        past = M[(M.index.month == d.month) & (M.index < d)].tail(max_years)
        n = past.notna().sum(); sig = past.mean()[n >= min_years]
        r = M.loc[d]; v = vol.loc[d]
        sig = sig[r.reindex(sig.index).notna() & v.reindex(sig.index).notna()]
        if len(sig) < 20: rows.append((d, np.nan)); continue
        hi = sig[sig >= sig.quantile(1 - q)].index; lo = sig[sig <= sig.quantile(q)].index
        w = pd.concat([1 / v[hi], -1 / v[lo]]); w /= w.abs().sum()
        g = (w * r[w.index]).sum() - (w.abs() * pd.Series({t: cost_of(t) for t in w.index})).sum()  # tout renouvelé chaque mois (prudent)
        rows.append((d, g))
    return pd.Series(dict(rows)).dropna()

def halloween(series, names):
    """Acheteur de novembre à avril, liquide de mai à octobre (actions)."""
    out = {}
    for t in names:
        s = series.get(t)
        if s is None: continue
        m = np.log(s.resample('ME').last()).diff().dropna()
        on = m.index.month.isin([11, 12, 1, 2, 3, 4])
        out[t] = (m.where(on, 0.0) - np.where(on & ~np.roll(on, 1), 0.0006, 0), m)
    return out

def turn_of_month(s, cost=0.0003):
    """Acheteur de la clôture de l'avant-dernier jour ouvré du mois à celle du 3e jour ouvré du mois suivant (4 séances)."""
    r = np.log(s).diff(); ym = s.index.to_period('M')
    pos = pd.Series(s.groupby(ym).cumcount().values, index=s.index); n = pd.Series(s.groupby(ym).transform('size').values, index=s.index)
    back = n - pos  # 1 = dernier jour du mois
    hold = (back == 1) | (pos <= 2)
    g = r.where(hold, 0.0)
    entry = hold & ~hold.shift(1, fill_value=False)
    return g - entry * cost

def pre_holiday(s, cost=0.0003):
    """Séance qui précède un jour férié de semaine (marché fermé un jour ouvré) : acheteur de la veille au soir à sa clôture."""
    r = np.log(s).diff(); d = s.index
    nxt = pd.Series(d[1:].tolist() + [d[-1]], index=d)
    nb = pd.Series(d + pd.offsets.BDay(1), index=d)
    pre = (nxt > nb) & (nxt != d)
    return (r.where(pre.shift(0), 0.0) - pre * cost).iloc[1:-1]

# ---------------------------------------------------------------- référence : stratégie en place
def swing_rule():
    from .swing import build, pnl, sharpe
    D = build(); te = np.where(D.year >= 2016)[0]
    d = pnl(D, te, (1 + np.sign(D.m20.values[te])) / 2)
    _, port = sharpe(d); port.index = pd.to_datetime(port.index, unit='s').normalize()
    return port

def main():
    print('Référence : règle en place (acheteur + tendance 1 mois, 11 marchés)…', flush=True)
    ref = swing_rule()
    print(f'  Sharpe 2016–26 {stats(ref)[0]:+.2f}\n')

    print('A. Carry sur devises (8 devises + dollar, taux directeurs BIS, change Yahoo), frais + surcoût de swap 0,5 %/an :')
    excess, diff, spot = fx_panel()
    vol = spot.rolling(60, min_periods=40).std().assign(USD=np.nan)
    vol['USD'] = vol.drop(columns='USD').mean(axis=1)
    costs = {c: v[3] for c, v in FX.items()} | {'USD': 0.0}
    W1 = monthly_weights(diff, vol)
    line('A1. carry 3 contre 3              ', run_book(W1, excess, costs), ref=ref)
    line('A1b. idem sans surcoût de swap    ', run_book(W1, excess, costs, markup=False))
    mom = excess.rolling(63).sum()
    W2 = monthly_weights(diff.rank(1) + mom.rank(1), vol)
    line('A2. carry + tendance 3 mois       ', run_book(W2, excess, costs), ref=ref)
    vix = yahoo('^VIX').reindex(excess.index).ffill()
    calm = (vix.shift(1) < 30).astype(float)
    line('A3. carry, coupé si VIX > 30      ', run_book(W1.mul(calm, axis=0), excess, costs), ref=ref)
    W4 = monthly_weights(excess.rolling(252).sum(), vol)
    line('A4. repère : tendance 12 mois devises', run_book(W4, excess, costs), ref=ref)
    W5 = monthly_weights(diff, vol); W5 = W5.where(W5 > 0, 0); W5 = W5.div(W5.abs().sum(axis=1).replace(0, 1), axis=0)
    line('A5. carry acheteur seul (3 meilleurs taux contre dollar)', run_book(W5, excess, costs), ref=ref)

    print('\nB. Saisonnalités :')
    S = all_yahoo()
    print(f'  ({len(S)} séries Yahoo de plus de 6 ans)')
    line('B1. même mois les années passées (20 % hauts − 20 % bas, mensuel)', same_month(S), per=12, ref=ref)
    eq = ['SPY', 'QQQ', 'IWM', 'DIA', 'EFA', 'EEM', 'VGK', 'EWJ', 'EWG', 'EWU', 'EWA', 'EWC', 'EWZ', 'EWY', 'EWT', 'FXI',
          '^N225', '^GDAXI', '^FTSE', '^FCHI', '^STOXX50E', '^HSI', '^AXJO', '^BSESN', '^BVSP', '^KS11']
    H = halloween(S, eq)
    winter = pd.concat([m[m.index.month.isin([11, 12, 1, 2, 3, 4])] for _, m in H.values()])
    summer = pd.concat([m[~m.index.month.isin([11, 12, 1, 2, 3, 4])] for _, m in H.values()])
    se = np.sqrt(winter.var() / len(winter) + summer.var() / len(summer))
    print(f'  B2. Halloween ({len(H)} indices actions) : mois nov–avr {winter.mean() * 100:+.2f} %/mois, mai–oct {summer.mean() * 100:+.2f} %/mois, '
          f'écart t {(winter.mean() - summer.mean()) / se:+.1f} (indices corrélés : t surestimé)')
    port_h = pd.concat([g for g, _ in H.values()], axis=1).mean(axis=1); port_b = pd.concat([m for _, m in H.values()], axis=1).mean(axis=1)
    line('      Halloween, moyenne des indices', port_h, per=12)
    line('      repère : toujours acheteur    ', port_b, per=12)
    spy = S['SPY']
    line('B3. tournant du mois SPY (1993–)', turn_of_month(spy), ref=ref)
    tm = turn_of_month(spy); print(f'      sous-périodes : 1993–2011 {stats(tm[tm.index.year <= 2011])[0]:+.2f} · 2012–2026 {stats(tm[tm.index.year >= 2012])[0]:+.2f}')
    for t in ['QQQ', 'IWM', 'EFA', '^N225', '^GDAXI']:
        if t in S: line(f'      tournant du mois {t}', turn_of_month(S[t]))
    line('B4. veille de jour férié SPY', pre_holiday(spy), ref=ref)

if __name__ == '__main__':
    main()
