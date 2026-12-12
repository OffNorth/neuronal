# neuronal — IA de trading « règle + ajustement » (paper trading seulement)

Une décision par jour, après la clôture de 00 h UTC, sur 11 marchés : crypto (BTC, ETH, SOL, BNB, XRP), Nasdaq,
S&P 500, Dow Jones, or, argent, euro/dollar (pétrole : pas d'historique). **Argent fictif uniquement** : aucune clé de
plateforme, aucun ordre réel.

## La stratégie
1. **Règle** : acheteur ; à plat quand le marché a baissé sur le dernier mois → base = (1 + signe(tendance 1 mois)) / 2.
2. **Ajustement IA** : un ensemble de 15 réseaux de neurones + des arbres (gradient boosting) prévoit le mouvement des
   5 jours suivants à partir de 16 entrées journalières (tendances de 1 jour à 1 an, volatilité, écart au plus haut /
   plus bas d'un an, tendance moyenne de tous les marchés) et d'un profil appris par marché.
3. **Position** = base + 0,5 × ajustement (borné), entre −1 et 1,5 unités de risque. 1 unité = un mouvement quotidien
   normal du marché qui vaut `RISK_PCT` % du capital (0,2 % par défaut) ; exposition totale ≤ `MAX_LEVERAGE` × capital (3).

## Résultats (honnêtes, hors échantillon, frais compris)
Test année par année 2016–2026 : modèles entraînés seulement sur les années d'avant. Ratio de Sharpe du portefeuille
(même risque par marché) — `docs/research-swing-ajustement-ia-2026-12-11.txt`, `docs/research-swing-robustesse-2026-12-11.txt` :

| Stratégie | Sharpe | Années positives |
|---|---|---|
| **Règle + ajustement IA (réseaux + arbres)** | **+1,12 à +1,23** | 9–10/11 |
| Règle seule (acheteur + tendance 1 mois) | +0,97 | 9/11 |
| Placebo (mêmes ajustements mélangés au hasard) | +0,88 à +0,99 | 8–9/11 |
| IA seule | +0,71 à +0,77 | 8/11 |
| Toujours acheteur | +0,64 | 8/11 |

Écart ajustement − règle seule : t = +2,0 à +2,4 selon l'horizon (5, 10, 20 jours). **Prudence** : une dizaine de
variantes ont été essayées et il n'y a que 11 années ; le gain est réel mais modeste et peut être en partie de la chance.
Essais sans avantage : IA entraînée directement au ratio gain/risque, IA qui compare les marchés entre eux, et
l'ancienne IA horaire (réseau GRU sur bougies 1 h, horizons 4 h et 24 h : −0,02 R par trade, t −1,0 à −1,4,
`docs/research-10marches-*.txt`).

## Organisation
| Partie | Langage | Rôle |
|---|---|---|
| `neuronal/swing.py` | Python | banc d'essai année par année (`MODEL=mlp\|gbm\|mix`, `HZ`, `SEEDS`…) |
| `neuronal/swing_train.py` | Python / PyTorch / scikit-learn | modèle final → `models/swing.json` + fichier de concordance |
| `engine/` | **Rust** | moteur en direct : clôtures journalières, entrées, réseaux, arbres, paper trading, Telegram |

Le moteur Rust refait exactement les calculs de Python : `cargo test` compare ses entrées, prévisions et positions à
`engine/tests/swing-fixture.json` (écarts mesurés : entrées 8·10⁻¹⁴, positions 3·10⁻⁸).

## Lancer
```
pip install -r requirements.txt
python3 -m neuronal.swing_train        # modèle final (à relancer chaque mois ; utilise les historiques 1 h)
cd engine && cargo test --release && cargo build --release
./target/release/neuronal              # tourne en continu ; --once pour un seul passage
```
Le moteur se réveille chaque heure. Il décide pour la veille quand tous les marchés attendus ont leur clôture
(crypto tous les jours, les autres en semaine), au plus tard à 06 h UTC ; un marché sans clôture garde sa position.
Sources : Binance (crypto) ; Dukascopy (autres, même source qu'à l'entraînement : fichiers mensuels, puis fichiers
journaliers pour le mois en cours). Si Dukascopy ne livre pas le mois en cours, la fin est complétée par Yahoo
(contrats à terme), raccordée sur le dernier jour commun pour éviter un saut de prix.
Telegram (facultatif) : variables d'environnement `TELEGRAM_TOKEN` et `TELEGRAM_CHAT_ID`.
Réglages : `CAPITAL` (10000), `RISK_PCT` (0.2), `MAX_LEVERAGE` (3), `BAND` (0,25 : on garde la position tant que la cible reste du même signe et à ±25 % d'elle — moins de frais, voir `docs/research-bande-ia-2026-12-12.txt` ; 0 = désactivé). État : `state/swing.json` ; cache Dukascopy : `state/cache/`.


## Compte à part « tournant du mois » (paper)
Acheteur du S&P 500 et du Nasdaq 100 pendant le dernier jour de bourse du mois et les 3 premiers du mois suivant
(`engine/src/tom.rs`, état `state/tom.json`). Test : Sharpe ≈ +0,4 sur SPY depuis 1993, stable, peu corrélé à l'IA ;
**dépend du vrai calendrier de la bourse de New York** (jours fériés, `neuronal/nyse.py`) : avec de simples jours de semaine
l'effet tombe de moitié. Réglages : `TOM_CAPITAL` (= `CAPITAL`), `TOM_RISK_PCT` (0,5).
Interface : https://marches-eight.vercel.app/ia.html (lit la branche `paper-state`).

## Paper trading automatique (GitHub Actions, gratuit)
Le workflow `.github/workflows/paper.yml` fait un passage par jour à 06:23 UTC (rattrapage à 09:23) une fois la PR
fusionnée dans `main`. Le carnet paper (`state/swing.json`) et les notes des news (`state/news.jsonl`) sont gardés sur
la branche `paper-state` (un commit par jour, historique complet). Secrets à ajouter dans
Settings → Secrets and variables → Actions : `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, et `ANTHROPIC_API_KEY` (news, en
observation seulement). Premier lancement : onglet Actions → « Paper trading IA » → Run workflow.
Évaluer les news plus tard : `git fetch origin paper-state && git checkout origin/paper-state -- state && python3 -m neuronal.news_eval`.
