# Boucle d'essais — IA « règle + ajustement »

Test année par année 2016–2026, 11 marchés tradés, frais compris (5 réseaux par essai). Repère : règle seule.

| Essai | Règle + ajustement IA | Années + | IA seule | Règle seule | t (vs règle) |
|---|---|---|---|---|---|
| actuel (mix, 5 réseaux) | +1.15 | 9/11 | +0.79 | +0.97 | +2.31 |
| + macro | +1.11 | 9/11 | +0.58 | +0.97 | +1.57 |
| + 100 marchés | +1.03 | 9/11 | +0.48 | +0.97 | +0.67 |
| + macro + 100 marchés | +0.92 | 9/11 | +0.25 | +0.97 | -0.40 |
| grand réseau 256-128-64 (macro + 100 marchés) | +0.86 | 9/11 | +0.11 | +0.97 | -1.11 |
| très grand réseau 512-256-128 (macro + 100 marchés) | +0.88 | 9/11 | +0.15 | +0.97 | -0.81 |
| mix grand réseau (macro + 100 marchés) | +0.86 | 9/11 | +0.03 | +0.97 | -1.08 |
| actuel, autres graines (robustesse) | +1.12 | 9/11 | +0.71 | +0.97 | +1.99 |
| petit réseau 32-16 | +1.09 | 9/11 | +0.73 | +0.97 | +1.63 |
| plus régularisé (dropout .4, wd .1) | +1.13 | 9/11 | +0.71 | +0.97 | +2.18 |
| sans contexte multi-marchés | +1.13 | 9/11 | +0.86 | +0.97 | +2.42 |
| horizon 10 jours | +1.18 | 9/11 | +0.83 | +0.97 | +2.71 |
| horizon 20 jours | +1.14 | 9/11 | +0.67 | +0.97 | +2.23 |
| cible relative aux autres marchés | +1.04 | 9/11 | +0.49 | +0.97 | +1.32 |
| horizon 10 jours, autres graines (confirmation) | +1.14 | 9/11 | +0.69 | +0.97 | +2.22 |
| horizon 10 jours, graines 200 | +1.15 | 9/11 | +0.67 | +0.97 | +2.29 |
| actuel, graines 200 | +1.13 | 9/11 | +0.76 | +0.97 | +2.10 |

## Conclusion (11/12/2026)

- Plus de données (macro, 100 marchés) et réseaux plus grands : moins bien que le modèle actuel (sur-apprentissage).
- Horizon 10 jours sur 3 jeux de graines : +1.18 / +1.14 / +1.15 (moyenne +1.16) contre modèle actuel +1.15 / +1.12 / +1.13 (moyenne +1.13).
  Écart +0.02 : dans le bruit, donc pas de changement.
- Tous les réglages finissent entre +1.04 et +1.18 : le modèle a atteint le plafond de ces données. Prochaine source de gain possible : une
  information nouvelle (news, en observation), pas des réglages.
