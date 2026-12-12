//! Paper trading (argent fictif) de « règle + ajustement IA » : une décision par jour, après la clôture de 00 h UTC.
//! Chaque marché reçoit une position en unités de risque (−1 … 1,5) ; 1 unité = un mouvement quotidien « normal »
//! (1 écart type) qui vaut RISK_PCT % du capital. Exposition totale plafonnée à MAX_LEVERAGE × le capital.
//! Frais : la moitié des frais aller-retour du marché sur chaque montant acheté ou vendu.
use crate::live::{month_start, year_month};
use crate::markets::MARKETS;
use crate::swing::{Model, Row};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Hold {
    pub w: f64, pub notional: f64, pub price: f64, pub day: i64,
    /// part « règle » (0, 0,5 ou 1) et ajustement de l'IA (−1 … 1) de la position, pour l'interface
    #[serde(default)] pub base: f64, #[serde(default)] pub adj: f64,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct State {
    pub equity: f64, pub start: f64, pub since: i64,
    #[serde(default)] pub last_day: i64,
    #[serde(default)] pub holds: BTreeMap<String, Hold>,
    #[serde(default)] pub fees: f64,
    #[serde(default)] pub curve: Vec<(i64, f64)>,
}

/// band : bande anti-frais — on ne retouche pas une position tant que le montant voulu reste à moins de band × lui-même du montant
/// tenu (même sens). 0,25 par défaut (docs/research-bande-ia-2026-12-12.txt : frais −37 pb/an, Sharpe +1,31 → +1,36) ; BAND=0 la coupe.
pub struct Settings { pub capital: f64, pub risk_pct: f64, pub max_lev: f64, pub band: f64 }
impl Settings {
    pub fn from_env() -> Settings {
        let f = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Settings { capital: f("CAPITAL", 10000.0), risk_pct: f("RISK_PCT", 0.2), max_lev: f("MAX_LEVERAGE", 3.0), band: f("BAND", 0.25).max(0.0) }
    }
}

pub fn load(path: &str, s: &Settings, now: i64) -> State {
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(State {
        equity: s.capital, start: s.capital, since: now, last_day: 0, holds: BTreeMap::new(), fees: 0.0, curve: vec![],
    })
}

pub fn save(path: &str, st: &State) -> std::io::Result<()> {
    if let Some(d) = std::path::Path::new(path).parent() { std::fs::create_dir_all(d)?; }
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(st).unwrap())?;
    std::fs::rename(tmp, path)
}

pub fn ymd(t: i64) -> String {
    let (y, m) = year_month(t);
    format!("{y}-{m:02}-{:02}", (t - month_start(y, m)) / 86400 + 1)
}

pub fn money(x: f64) -> String {
    let s = format!("{:.0}", x.abs());
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 { out.push(' '); }
        out.push(ch);
    }
    format!("{}{out} $", if x < 0.0 { "−" } else { "" })
}

/// Décision du jour `d` : solde les positions sur les nouvelles clôtures, puis fixe les nouvelles positions.
/// Un marché sans nouvelle clôture (week-end, jour férié, données en retard) garde sa position. Retourne le message.
/// Montant à tenir : le montant actuel s'il est assez proche du montant voulu (même sens, écart ≤ band × voulu), sinon le voulu.
pub fn keep_or(marked: f64, target: f64, band: f64) -> f64 {
    if band > 0.0 && marked != 0.0 && target != 0.0 && marked.signum() == target.signum() && (target - marked).abs() <= band * target.abs() { marked } else { target }
}

pub fn step(st: &mut State, model: &Model, rows: &HashMap<usize, Vec<Row>>, s: &Settings, d: i64) -> String {
    let before = st.equity;
    let mut plan = vec![]; // (marché, montant actuel réévalué, cible, ligne, décision)
    for &mid in &model.markets {
        let id = MARKETS[mid].id;
        let Some(r) = rows.get(&mid).and_then(|v| v.iter().rev().find(|r| r.day <= d)) else { continue };
        let held = st.holds.get(id).cloned();
        if held.as_ref().is_some_and(|h| h.day >= r.day) { continue; }
        let marked = match &held {
            Some(h) => { st.equity += h.notional * (r.close / h.price - 1.0); h.notional * r.close / h.price }
            None => 0.0,
        };
        let dec = model.decide(mid, &r.x);
        plan.push((mid, marked, dec.pos, r.clone(), dec));
    }
    let risk = st.equity * s.risk_pct / 100.0;
    let mut targets: Vec<f64> = plan.iter().map(|(_, _, w, r, _)| w * risk / r.vol).collect();
    let others: f64 = st.holds.iter().filter(|(k, _)| !plan.iter().any(|p| MARKETS[p.0].id == k.as_str())).map(|(_, h)| h.notional.abs()).sum();
    let gross = others + targets.iter().map(|t| t.abs()).sum::<f64>();
    if gross > s.max_lev * st.equity { let k = (s.max_lev * st.equity - others).max(0.0) / (gross - others); targets.iter_mut().for_each(|t| *t *= k); }
    let mut lines = vec![];
    for ((mid, marked, w, r, dec), t) in plan.iter().zip(&targets) {
        let t = &keep_or(*marked, *t, s.band);
        let fee = (t - marked).abs() * MARKETS[*mid].cost / 2.0;
        st.equity -= fee; st.fees += fee;
        let id = MARKETS[*mid].id;
        st.holds.insert(id.to_string(), Hold { w: *w, notional: *t, price: r.close, day: r.day, base: dec.base, adj: dec.adj });
        let arrow = if *w > 0.05 { "🟢" } else if *w < -0.05 { "🔴" } else { "⚪" };
        lines.push(format!("{arrow} {id:7} {w:+.2} (règle {:.1}, IA {:+.2}) · {}", dec.base, dec.adj, money(*t)));
    }
    st.last_day = d;
    st.curve.push((d, st.equity));
    let day_pct = (st.equity / before - 1.0) * 100.0;
    let tot_pct = (st.equity / st.start - 1.0) * 100.0;
    format!("📅 <b>{}</b> · capital {} ({day_pct:+.2} % sur la journée, {tot_pct:+.2} % depuis le début, frais {})\n<pre>{}</pre>",
        ymd(d), money(st.equity), money(st.fees), if lines.is_empty() { "aucune nouvelle clôture".to_string() } else { lines.join("\n") })
}

#[cfg(test)]
mod band_tests {
    use super::keep_or;
    #[test]
    fn bande_anti_frais() {
        assert_eq!(keep_or(1000.0, 1200.0, 0.25), 1000.0, "écart 17 % du voulu : on garde");
        assert_eq!(keep_or(1000.0, 1500.0, 0.25), 1500.0, "écart 33 % : on retouche");
        assert_eq!(keep_or(1000.0, -1000.0, 0.25), -1000.0, "changement de sens : toujours");
        assert_eq!(keep_or(1000.0, 0.0, 0.25), 0.0, "sortie : toujours");
        assert_eq!(keep_or(0.0, 500.0, 0.25), 500.0, "entrée : toujours");
        assert_eq!(keep_or(1000.0, 1100.0, 0.0), 1100.0, "BAND=0 : comme avant");
    }
}
