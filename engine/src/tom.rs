//! Compte paper séparé « tournant du mois » : acheteur du S&P 500 et du Nasdaq 100 pendant le dernier jour de bourse du
//! mois et les 3 premiers du mois suivant (≈ 4 séances par mois), liquide le reste du temps.
//! Test (docs/research-carry-saisons-2026-12-11.txt) : Sharpe ≈ +0,4 depuis 1993 sur SPY, stable dans le temps, peu corrélé
//! à « règle + ajustement IA » ; faible seul, d'où un compte à part et un risque réduit.
//! Calendrier : jours fériés de la bourse de New York (règles fixes, comme neuronal/nyse.py) ; sans eux l'effet se perd.
//! Taille : 1 unité = un mouvement quotidien normal qui vaut TOM_RISK_PCT % du capital (0,5 par défaut), par indice.
use crate::book::{money, Hold, Settings, State};
use crate::markets::MARKETS;
use crate::swing::Row;
use std::collections::HashMap;

pub const IDS: [&str; 2] = ["spx", "nas100"];

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400); let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}
fn civil(z: i64) -> (i64, i64, i64) {
    let z = z + 719468; let era = z.div_euclid(146097); let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153; let d = doy - (153 * mp + 2) / 5 + 1; let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}
/// 0 = lundi … 6 = dimanche (jour en nombre de jours depuis 1970-01-01, un jeudi).
fn weekday(z: i64) -> i64 { (z + 3).rem_euclid(7) }
fn easter(y: i64) -> i64 {
    let (a, b, c) = (y % 19, y / 100, y % 100); let (d, e) = (b / 4, b % 4); let f = (b + 8) / 25; let g = (b - f + 1) / 3;
    let h = (19 * a + b - d - g + 15) % 30; let (i, k) = (c / 4, c % 4); let l = (32 + 2 * e + 2 * i - h - k) % 7; let m = (a + 11 * h + 22 * l) / 451;
    days_from_civil(y, (h + l - 7 * m + 114) / 31, (h + l - 7 * m + 114) % 31 + 1)
}
fn nth(y: i64, m: i64, wd: i64, n: i64) -> i64 {
    if n > 0 { let d = days_from_civil(y, m, 1); d + (wd - weekday(d)).rem_euclid(7) + 7 * (n - 1) }
    else { let d = days_from_civil(if m == 12 { y + 1 } else { y }, m % 12 + 1, 1) - 1; d - (weekday(d) - wd).rem_euclid(7) }
}
fn observed(d: i64) -> i64 { match weekday(d) { 6 => d + 1, 5 => d - 1, _ => d } }
pub fn holidays(y: i64) -> Vec<i64> {
    let mut h = vec![nth(y, 1, 0, 3), nth(y, 2, 0, 3), easter(y) - 2, nth(y, 5, 0, -1), nth(y, 9, 0, 1), nth(y, 11, 3, 4),
        observed(days_from_civil(y, 7, 4)), observed(days_from_civil(y, 12, 25))];
    if y >= 2022 { h.push(observed(days_from_civil(y, 6, 19))); }
    let nyd = days_from_civil(y, 1, 1);
    if weekday(nyd) != 5 { h.push(observed(nyd)); }
    h
}
/// Jour de bourse à New York ? (`z` en jours depuis 1970-01-01)
pub fn is_trading(z: i64) -> bool { weekday(z) < 5 && !holidays(civil(z).0).contains(&z) }

/// Le rendement de la séance `z` fait-il partie du tournant du mois (dernier jour de bourse, ou l'un des 3 premiers) ?
pub fn in_window(z: i64) -> bool {
    if !is_trading(z) { return false; }
    let (y, m, _) = civil(z);
    let days: Vec<i64> = (days_from_civil(y, m, 1)..days_from_civil(if m == 12 { y + 1 } else { y }, m % 12 + 1, 1)).filter(|&d| is_trading(d)).collect();
    let i = days.iter().position(|&d| d == z).unwrap();
    i <= 2 || i == days.len() - 1
}
fn next_trading(z: i64) -> i64 { let mut d = z + 1; while !is_trading(d) { d += 1; } d }

/// Décision après la clôture de `d` (secondes) : position pour la prochaine séance. Retourne une ligne de message (vide si
/// aucune nouvelle clôture d'indice).
pub fn step(st: &mut State, rows: &HashMap<usize, Vec<Row>>, s: &Settings, risk_pct: f64, d: i64) -> String {
    let before = st.equity; let mut lines = vec![]; let mut plan = vec![];
    for id in IDS {
        let Some(mid) = MARKETS.iter().position(|m| m.id == id) else { continue };
        let Some(r) = rows.get(&mid).and_then(|v| v.iter().rev().find(|r| r.day <= d)) else { continue };
        let held = st.holds.get(id).cloned();
        if held.as_ref().is_some_and(|h| h.day >= r.day) { continue; }
        let marked = match &held { Some(h) => { st.equity += h.notional * (r.close / h.price - 1.0); h.notional * r.close / h.price } None => 0.0 };
        plan.push((mid, id, marked, r.clone()));
    }
    if plan.is_empty() { return String::new(); }
    for (mid, id, marked, r) in &plan {
        let n = next_trading(r.day.div_euclid(86400));
        let w = if in_window(n) { 1.0 } else { 0.0 };
        let mut t = w * st.equity * risk_pct / 100.0 / r.vol;
        t = t.min(s.max_lev * st.equity / IDS.len() as f64);
        let fee = (t - marked).abs() * MARKETS[*mid].cost / 2.0;
        st.equity -= fee; st.fees += fee;
        st.holds.insert(id.to_string(), Hold { w, notional: t, price: r.close, day: r.day, ..Default::default() });
        lines.push(format!("{} {id:7} {} · {}", if w > 0.0 { "🟢" } else { "⚪" }, if w > 0.0 { "acheteur" } else { "liquide " }, money(t)));
    }
    st.last_day = d; st.curve.push((d, st.equity));
    format!("\n\n🗓️ <b>Tournant du mois</b> (compte à part) · capital {} ({:+.2} % sur la journée, {:+.2} % depuis le début)\n<pre>{}</pre>",
        money(st.equity), (st.equity / before - 1.0) * 100.0, (st.equity / st.start - 1.0) * 100.0, lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calendrier_nyse() {
        let z = |y, m, d| days_from_civil(y, m, d);
        assert_eq!(civil(z(2026, 12, 11)), (2026, 12, 11));
        for (y, m, d) in [(2026, 1, 1), (2026, 1, 19), (2026, 2, 16), (2026, 4, 3), (2026, 5, 25), (2026, 6, 19), (2026, 7, 3), (2026, 9, 7), (2026, 11, 26), (2026, 12, 25), (2022, 12, 26), (2021, 12, 24), (2027, 7, 5)] {
            assert!(!is_trading(z(y, m, d)), "{y}-{m}-{d} devrait être férié");
        }
        assert!(is_trading(z(2021, 12, 31))); // 1er janvier 2022 un samedi : le 31 décembre reste ouvert
        // janvier 2026 : 1er férié → fenêtre 2, 5, 6 janvier et 30 janvier (dernier jour)
        let win: Vec<i64> = (1..=31).filter(|&d| in_window(z(2026, 1, d))).collect();
        assert_eq!(win, vec![2, 5, 6, 30]);
        let win: Vec<i64> = (1..=30).filter(|&d| in_window(z(2026, 9, d))).collect();
        assert_eq!(win, vec![1, 2, 3, 30]); // 7 septembre (Labor Day) hors fenêtre de toute façon
    }
}
