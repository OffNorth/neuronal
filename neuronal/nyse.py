"""Jours fériés de la bourse de New York (règles fixes, sans fermetures exceptionnelles) — même calcul que engine/src/tom.rs."""
import datetime as dt

def easter(y):
    a = y % 19; b = y // 100; c = y % 100; d = b // 4; e = b % 4; f = (b + 8) // 25; g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30; i = c // 4; k = c % 4; l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451
    mo = (h + l - 7 * m + 114) // 31; da = (h + l - 7 * m + 114) % 31 + 1
    return dt.date(y, mo, da)

def nth(y, m, wd, n):  # n-ième jour de semaine wd (0 = lundi) du mois ; n = -1 : le dernier
    if n > 0:
        d = dt.date(y, m, 1); d += dt.timedelta((wd - d.weekday()) % 7); return d + dt.timedelta(7 * (n - 1))
    d = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(1); return d - dt.timedelta((d.weekday() - wd) % 7)

def observed(d):
    return d + dt.timedelta(1) if d.weekday() == 6 else d - dt.timedelta(1) if d.weekday() == 5 else d

def holidays(y):
    h = {nth(y, 1, 0, 3), nth(y, 2, 0, 3), easter(y) - dt.timedelta(2), nth(y, 5, 0, -1), nth(y, 9, 0, 1), nth(y, 11, 3, 4),
         observed(dt.date(y, 7, 4)), observed(dt.date(y, 12, 25))}
    if y >= 2022: h.add(observed(dt.date(y, 6, 19)))
    nyd = dt.date(y, 1, 1)
    if nyd.weekday() != 5: h.add(observed(nyd))  # 1er janvier un samedi : pas de jour chômé le vendredi d'avant
    return h

def is_trading(d):
    return d.weekday() < 5 and d not in holidays(d.year)
