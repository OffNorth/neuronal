"""Paper trading de l'IA neuronale (argent fictif) : toutes les 4 heures (00, 04, 08, 12, 16, 20 h UTC), pour chaque marché
ouvert, le réseau prévoit le mouvement des 4 heures suivantes ; au-delà du seuil : achat ou vente, fermé 4 heures plus tard.
Taille : un mouvement « normal » (1 écart type sur 4 h) = RISK_PCT % du capital. Frais déduits (neuronal/markets.py).
  python3 -m neuronal.paper          → tourne en continu
  python3 -m neuronal.paper --once   → un seul passage (tâche planifiée)
Telegram (facultatif) : variables d'environnement TELEGRAM_TOKEN et TELEGRAM_CHAT_ID. État : state/paper.json."""
import json, os, sys, time, urllib.parse, urllib.request, datetime as dt
import numpy as np
from .markets import MARKETS
from .features import prepare, samples, MK, H
from . import infer, live

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'state', 'paper.json')
CAPITAL = float(os.environ.get('CAPITAL', 10000))
RISK_PCT = float(os.environ.get('RISK_PCT', 0.5))
MAX_LEV = float(os.environ.get('MAX_LEVERAGE', 3))  # par position

def load():
    try: return json.load(open(STATE))
    except Exception: return {'equity': CAPITAL, 'start': CAPITAL, 'open': {}, 'closed': [], 'since': int(time.time())}
def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); tmp = STATE + '.tmp'
    json.dump(st, open(tmp, 'w'), indent=1); os.replace(tmp, STATE)

def tg(text):
    tok, chat = os.environ.get('TELEGRAM_TOKEN'), os.environ.get('TELEGRAM_CHAT_ID')
    print(text, flush=True)
    if not tok or not chat: return
    try:
        data = urllib.parse.urlencode({'chat_id': chat, 'text': text, 'parse_mode': 'HTML', 'disable_web_page_preview': 'true'}).encode()
        urllib.request.urlopen(f'https://api.telegram.org/bot{tok}/sendMessage', data, timeout=20)
    except Exception as e:
        print('Telegram indisponible :', e, flush=True)

def step(now=None, nets=None, meta=None, bars=None):
    """Un passage : ferme les positions arrivées à 4 h, puis décide pour la nouvelle tranche. Retourne les messages."""
    now = now or time.time()
    if nets is None: nets, meta = infer.load()
    st = load(); msgs = []
    bars = bars if bars is not None else live.recent(now)
    P = prepare(bars); last = {m: (P[m].c.values[-1], int(P[m].t.values[-1]) + 3600) for m in MK if len(P[m])}
    # 1. fermetures
    for k, p in list(st['open'].items()):
        if now >= p['exitT'] and p['market'] in last:
            c, tc = last[p['market']]
            gain = p['side'] * p['notional'] * (c / p['entry'] - 1) - p['notional'] * MARKETS[p['market']][4]
            st['equity'] += gain; p.update(exit=c, closedT=int(now), pnl=round(gain, 2)); st['closed'].append(p); del st['open'][k]
            msgs.append(f"{'🟢' if gain >= 0 else '🔴'} {p['market']} {'achat' if p['side'] > 0 else 'vente'} fermé : {gain:+.2f} $ ({p['entry']:.5g} → {c:.5g})")
    # 2. décisions (fin de tranche de 4 h, bougie toute fraîche seulement : marché ouvert)
    slot = int(now // (H * 3600) * H * 3600)
    if st.get('lastSlot') != slot:
        st['lastSlot'] = slot; decided = []
        for m in MK:
            if m not in last or last[m][1] != slot or any(p['market'] == m for p in st['open'].values()): continue
            S = samples(P, m, with_target=False)
            if not len(S['ts']) or S['ts'][-1] != slot: continue
            pred = float(infer.predict(nets, S['seq'][-1:], S['ctx'][-1:], S['mid'][-1:])[0])
            decided.append(f'{m} {pred:+.2f}')
            if abs(pred) <= meta['threshold']: continue
            vol = float(S['vol'][-1]); side = 1 if pred > 0 else -1; entry = float(last[m][0])
            notional = min(st['equity'] * RISK_PCT / 100 / (vol * np.sqrt(H)), st['equity'] * MAX_LEV)
            k = f'{m}:{slot}'
            st['open'][k] = dict(market=m, side=side, entry=entry, notional=round(notional, 2), pred=round(pred, 3), entryT=slot, exitT=slot + H * 3600)
            msgs.append(f"{'📈' if side > 0 else '📉'} {m} {'ACHAT' if side > 0 else 'VENTE'} à {entry:.5g} · prévision {pred:+.2f} écart type · {notional:,.0f} $ · sortie dans 4 h")
        if decided: print('prévisions :', ', '.join(decided), flush=True)
    st['closed'] = st['closed'][-2000:]
    save(st)
    if msgs:
        n = len(st['closed']); w = sum(p['pnl'] > 0 for p in st['closed'])
        msgs.append(f"💼 capital fictif {st['equity']:,.2f} $ ({(st['equity'] / st['start'] - 1) * 100:+.2f} %) · {n} trades fermés, {w / n * 100 if n else 0:.0f} % gagnants")
        tg('🤖 <b>IA neuronale</b>\n' + '\n'.join(msgs))
    return msgs

def main():
    nets, meta = infer.load()
    tg(f"🤖 IA neuronale démarrée (paper) · modèle du {meta.get('date')} · seuil {meta['threshold']} · {len(MK)} marchés")
    while True:
        try: step(nets=nets, meta=meta)
        except Exception as e: print('erreur :', e, flush=True)
        if '--once' in sys.argv: break
        now = time.time(); time.sleep(3600 - now % 3600 + 90)  # chaque heure, 1 min 30 après la clôture de la bougie

if __name__ == '__main__':
    main()
