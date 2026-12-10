//! Paper trading (argent fictif), comme neuronal/paper.py : toutes les 4 h (00, 04, … 20 h UTC), pour chaque marché ouvert,
//! le réseau prévoit le mouvement des 4 h suivantes ; au-delà du seuil : achat ou vente, fermé 4 h plus tard.
//! Taille : un mouvement « normal » (1 écart type sur 4 h) = RISK_PCT % du capital, plafonné à MAX_LEVERAGE × le capital.
use crate::features::{prepare, sample_at, Bars, H};
use crate::markets::MARKETS;
use crate::net::Model;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Pos {
    pub market: String, pub side: i32, pub entry: f64, pub notional: f64, pub pred: f64,
    #[serde(rename = "entryT")] pub entry_t: i64,
    #[serde(rename = "exitT")] pub exit_t: i64,
    #[serde(skip_serializing_if = "Option::is_none")] pub exit: Option<f64>,
    #[serde(rename = "closedT", skip_serializing_if = "Option::is_none")] pub closed_t: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub pnl: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct State {
    pub equity: f64, pub start: f64,
    pub open: BTreeMap<String, Pos>,
    pub closed: Vec<Pos>,
    pub since: i64,
    #[serde(rename = "lastSlot", default)] pub last_slot: Option<i64>,
}

pub struct Settings { pub capital: f64, pub risk_pct: f64, pub max_lev: f64 }
impl Settings {
    pub fn from_env() -> Settings {
        let f = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Settings { capital: f("CAPITAL", 10000.0), risk_pct: f("RISK_PCT", 0.5), max_lev: f("MAX_LEVERAGE", 3.0) }
    }
}

pub fn load(path: &str, s: &Settings, now: i64) -> State {
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(State {
        equity: s.capital, start: s.capital, open: BTreeMap::new(), closed: vec![], since: now, last_slot: None,
    })
}
pub fn save(path: &str, st: &State) -> std::io::Result<()> {
    if let Some(d) = std::path::Path::new(path).parent() { std::fs::create_dir_all(d)?; }
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(st).unwrap())?;
    std::fs::rename(tmp, path)
}

fn r2(x: f64) -> f64 { (x * 100.0).round() / 100.0 }

/// Un passage : ferme les positions arrivées à échéance, puis décide pour la nouvelle tranche de 4 h. Retourne les messages.
pub fn step(st: &mut State, bars: &[Bars], model: &Model, s: &Settings, now: i64) -> (Vec<String>, Vec<String>) {
    let all: Vec<_> = bars.iter().map(prepare).collect();
    let last: Vec<Option<(f64, i64)>> = all.iter().map(|p| p.c.last().map(|&c| (c, p.t[p.t.len() - 1] + 3600))).collect();
    let mut msgs = vec![];
    // 1. fermetures
    let keys: Vec<String> = st.open.keys().cloned().collect();
    for k in keys {
        let p = &st.open[&k];
        let Some(mi) = MARKETS.iter().position(|m| m.id == p.market) else { continue };
        let Some((c, _)) = last[mi] else { continue };
        if now < p.exit_t { continue; }
        let mut p = st.open.remove(&k).unwrap();
        let gain = p.side as f64 * p.notional * (c / p.entry - 1.0) - p.notional * MARKETS[mi].cost;
        st.equity += gain;
        p.exit = Some(c); p.closed_t = Some(now); p.pnl = Some(r2(gain));
        msgs.push(format!("{} {} {} fermé : {:+.2} $ ({} → {})", if gain >= 0.0 { "🟢" } else { "🔴" }, p.market,
            if p.side > 0 { "achat" } else { "vente" }, gain, sig5(p.entry), sig5(c)));
        st.closed.push(p);
    }
    // 2. décisions (bougie toute fraîche seulement : marché ouvert)
    let slot = now.div_euclid(H * 3600) * H * 3600;
    let mut preds = vec![];
    if st.last_slot != Some(slot) {
        st.last_slot = Some(slot);
        for (mi, m) in MARKETS.iter().enumerate() {
            if last[mi].map(|l| l.1) != Some(slot) || st.open.values().any(|p| p.market == m.id) { continue; }
            let Some(x) = sample_at(&all, mi, slot) else { continue };
            let pred = model.predict(&x.seq, &x.ctx, mi);
            preds.push(format!("{} {:+.2}", m.id, pred));
            if pred.abs() <= model.threshold { continue; }
            let side = if pred > 0.0 { 1 } else { -1 };
            let notional = (st.equity * s.risk_pct / 100.0 / (x.vol * (H as f64).sqrt())).min(st.equity * s.max_lev);
            st.open.insert(format!("{}:{slot}", m.id), Pos {
                market: m.id.into(), side, entry: x.close, notional: r2(notional), pred: (pred * 1000.0).round() / 1000.0,
                entry_t: slot, exit_t: slot + H * 3600, exit: None, closed_t: None, pnl: None,
            });
            msgs.push(format!("{} {} {} à {} · prévision {:+.2} écart type · {:.0} $ · sortie dans 4 h",
                if side > 0 { "📈" } else { "📉" }, m.id, if side > 0 { "ACHAT" } else { "VENTE" }, sig5(x.close), pred, notional));
        }
    }
    let n = st.closed.len();
    if n > 2000 { st.closed.drain(..n - 2000); }
    if !msgs.is_empty() {
        let n = st.closed.len();
        let w = st.closed.iter().filter(|p| p.pnl.unwrap_or(0.0) > 0.0).count();
        msgs.push(format!("💼 capital fictif {:.2} $ ({:+.2} %) · {} trades fermés, {:.0} % gagnants", st.equity,
            (st.equity / st.start - 1.0) * 100.0, n, if n > 0 { w as f64 / n as f64 * 100.0 } else { 0.0 }));
    }
    (msgs, preds)
}

/// Prix lisible à 5 chiffres significatifs (comme « :.5g » en Python, sans notation scientifique).
pub fn sig5(x: f64) -> String {
    if x == 0.0 || !x.is_finite() { return format!("{x}"); }
    let d = (4 - x.abs().log10().floor() as i32).max(0) as usize;
    let s = format!("{x:.d$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}
