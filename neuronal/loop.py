"""Boucle d'essais : lance des configurations de neuronal.swing (2 à la fois), lit leurs résultats et tient un tableau
à jour dans docs/boucle-essais.md. Une configuration déjà faite n'est pas relancée.
  python3 -m neuronal.loop [fichier de configurations JSON]
Repère à battre : « règle + ajustement IA » du modèle actuel (MODEL=mix)."""
import os, re, sys, json, time, subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'loop'); DOC = os.path.join(ROOT, 'docs', 'boucle-essais.md')
BIG = {'EXTRA': '1', 'BATCH': '1024'}
CONFIGS = {
    'actuel (mix, 5 réseaux)': {'MODEL': 'mix'},
    '+ macro': {'MODEL': 'mix', 'MACRO': '1'},
    '+ 100 marchés': {'MODEL': 'mix', **BIG},
    '+ macro + 100 marchés': {'MODEL': 'mix', 'MACRO': '1', **BIG},
    'grand réseau 256-128-64 (macro + 100 marchés)': {'MODEL': 'mlp', 'MACRO': '1', 'WIDTH': '256', 'DEPTH': '3', 'EMB': '8', **BIG},
    'très grand réseau 512-256-128 (macro + 100 marchés)': {'MODEL': 'mlp', 'MACRO': '1', 'WIDTH': '512', 'DEPTH': '3', 'EMB': '16', 'DROP': '0.3', **BIG},
    'mix grand réseau (macro + 100 marchés)': {'MODEL': 'mix', 'MACRO': '1', 'WIDTH': '256', 'DEPTH': '3', 'EMB': '8', **BIG},
}

def slug(name): return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')

def summary(path):
    if not os.path.exists(path): return None
    t = open(path).read()
    if 'Écart ajustement' not in t: return None
    g = lambda k: re.search(rf'{re.escape(k)}\s+([+-]\d\.\d\d) · années positives (\d+/\d+)', t)
    adj, rule, ia = g('règle + ajustement IA '), g('acheteur + tendance 1 mois'), g('IA ')
    tt = re.search(r't = ([+-]\d+\.\d\d)', t)
    return {'adj': adj.group(1), 'years': adj.group(2), 'rule': rule.group(1), 'ia': ia.group(1), 't': tt.group(1)}

def write_doc(configs):
    lines = ['# Boucle d\'essais — IA « règle + ajustement »', '',
             'Test année par année 2016–2026, 11 marchés tradés, frais compris (5 réseaux par essai). Repère : règle seule.', '',
             '| Essai | Règle + ajustement IA | Années + | IA seule | Règle seule | t (vs règle) |', '|---|---|---|---|---|---|']
    for name in configs:
        s = summary(os.path.join(OUT, slug(name) + '.txt'))
        lines.append(f'| {name} | ' + (' | '.join([s['adj'], s['years'], s['ia'], s['rule'], s['t']]) if s else 'en cours / à faire | | | |') + ' |')
    os.makedirs(os.path.dirname(DOC), exist_ok=True); open(DOC, 'w').write('\n'.join(lines) + '\n')

def main():
    configs = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else CONFIGS
    os.makedirs(OUT, exist_ok=True)
    todo = [n for n in configs if summary(os.path.join(OUT, slug(n) + '.txt')) is None]
    running = []
    while todo or running:
        while todo and len(running) < 2:
            n = todo.pop(0); env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', **configs[n]}
            f = open(os.path.join(OUT, slug(n) + '.txt'), 'w')
            running.append((n, subprocess.Popen([sys.executable, '-m', 'neuronal.swing'], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)))
            print('lancé :', n, flush=True)
        time.sleep(20)
        for r in list(running):
            if r[1].poll() is not None: running.remove(r); print('fini :', r[0], summary(os.path.join(OUT, slug(r[0]) + '.txt')), flush=True)
        write_doc(configs)
    write_doc(configs)

if __name__ == '__main__':
    main()
