# neuronal — IA neuronale de trading (paper trading seulement)

Une IA qui décide toute seule, toutes les 4 heures (00, 04, 08, 12, 16, 20 h UTC), d'acheter ou de vendre 12 marchés :
crypto (BTC, ETH, SOL, BNB, XRP), Nasdaq, S&P 500, Dow Jones, or, argent, pétrole, euro/dollar. Chaque position est
fermée 4 heures plus tard. **Argent fictif uniquement** : aucune clé de plateforme, aucun ordre réel.

## Le réseau
- Mémoire (GRU) sur les 48 dernières bougies d'une heure du marché : rendement, amplitude, corps, volume.
- Contexte : mouvements sur 1 h / 4 h / 24 h des 12 marchés, heure du jour, jour de la semaine.
- Un « profil » appris par marché.
- Sortie : mouvement prévu des 4 heures suivantes, en écarts types. Au-delà d'un seuil (choisi sur l'année
  précédente), l'IA prend position ; taille = 0,5 % du capital pour un mouvement normal, au plus 3 × le capital.

## Organisation
| Partie | Langage | Rôle |
|---|---|---|
| `neuronal/history.py` | Python | historique 1 h (Binance, Dukascopy) |
| `neuronal/research.py` | Python | test honnête année par année (réseaux entraînés seulement sur le passé, frais compris) |
| `neuronal/train.py` | Python / PyTorch | entraînement final → `models/neuronal-weights.json` |
| `engine/` | **Rust** | moteur en direct : cours, entrées, réseau, paper trading, Telegram |

Le moteur Rust refait exactement les calculs de Python : `cargo test` compare ses entrées et prévisions à un fichier
de référence produit par Python (`python3 -m neuronal.parity`) ; écart mesuré : 4·10⁻⁸.

## Lancer
```
pip install -r requirements.txt
python3 -m neuronal.history 2017       # long : Dukascopy limite le débit
python3 -m neuronal.research           # résultats année par année
python3 -m neuronal.train              # modèle final
cd engine && cargo build --release
./target/release/neuronal              # chaque heure ; --once pour un seul passage
```
Telegram (facultatif) : variables d'environnement `TELEGRAM_TOKEN` et `TELEGRAM_CHAT_ID`.
Réglages : `CAPITAL` (10000), `RISK_PCT` (0.5), `MAX_LEVERAGE` (3). État : `state/paper.json`.

## Résultats (honnêtes)
**Crypto seule (11/12/2026, les autres marchés pas encore téléchargés)** — `docs/research-crypto-2026-12-11.txt` :
2020–2026, 7 810 trades, **−0,018 R par trade (t −1,2), 3 années positives sur 7**. C'est mieux que le hasard
(−0,084 R, qui correspond surtout aux frais) parce que l'IA trade moins, mais **ce n'est pas un avantage** :
sur la crypto seule, le réseau ne bat pas les frais.

**10 marchés (sans or ni pétrole, encore en téléchargement)** :
| Horizon | Trades | R par trade | t | Années positives | Hasard | Toujours acheteur |
|---|---|---|---|---|---|---|
| 4 h | 5 073 | −0,019 | −1,0 | 3/7 | −0,087 | −0,077 |
| 24 h | 8 725 | −0,017 | −1,4 | 4/7 | −0,035 | −0,013 |

Détail : `docs/research-10marches-4h-2026-12-11.txt`, `docs/research-10marches-24h-2026-12-11.txt`.
**Conclusion à ce stade : pas d'avantage.** Sur 24 h, l'IA fait même un peu moins bien que « toujours acheteur ».
Aucun marché n'est nettement positif sur les deux horizons (argent +0,09 R à 4 h mais −0,02 R à 24 h : bruit).
Le test avec les 12 marchés sera ajouté quand l'or et le pétrole seront téléchargés.
