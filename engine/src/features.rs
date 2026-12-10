//! Entrées du réseau : mêmes calculs que neuronal/features.py (voir ce fichier pour le détail), testés à l'identique.
use crate::markets::MARKETS;

pub const SEQ: usize = 48;
pub const H: i64 = 4;
pub const VOLWIN: usize = 480;
pub const NSEQ: usize = 4;
pub fn nctx() -> usize { MARKETS.len() * 3 + 4 }

#[derive(Clone, Debug, Default)]
pub struct Bars { pub t: Vec<i64>, pub o: Vec<f64>, pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub v: Vec<f64> }

/// Colonnes calculées d'un marché (comme `prepare` en Python).
pub struct Prep { pub t: Vec<i64>, pub c: Vec<f64>, pub vol: Vec<f64>, pub feats: Vec<[f64; NSEQ]> }

/// Écart type glissant façon pandas : fenêtre des `win` dernières lignes, valeurs non NaN, au moins `minp`, ddof = 1.
fn rolling(x: &[f64], win: usize, minp: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![f64::NAN; x.len()];
    let mut sd = vec![f64::NAN; x.len()];
    for i in 0..x.len() {
        let lo = (i + 1).saturating_sub(win);
        let vals: Vec<f64> = x[lo..=i].iter().copied().filter(|v| v.is_finite()).collect();
        if vals.len() >= minp {
            let n = vals.len() as f64;
            let m = vals.iter().sum::<f64>() / n;
            mean[i] = m;
            if vals.len() > 1 { sd[i] = (vals.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt(); }
        }
    }
    (mean, sd)
}

pub fn prepare(b: &Bars) -> Prep {
    let n = b.c.len();
    let mut r = vec![f64::NAN; n];
    for i in 1..n { r[i] = (b.c[i] / b.c[i - 1]).ln(); }
    let (_, vol) = rolling(&r, VOLWIN, VOLWIN / 2);
    let lv: Vec<f64> = b.v.iter().map(|v| v.ln_1p()).collect();
    let (lm, ls) = rolling(&lv, VOLWIN, VOLWIN / 2);
    let feats = (0..n).map(|i| [
        r[i] / vol[i],
        (b.h[i] / b.l[i]).ln() / vol[i],
        (b.c[i] / b.o[i]).ln() / vol[i],
        (lv[i] - lm[i]) / (ls[i] + 1e-9),
    ]).collect();
    Prep { t: b.t.clone(), c: b.c.clone(), vol, feats }
}

/// Indice de la dernière bougie finie à l'instant `ts` (bougie de t couvre [t, t + 1 h)), ou None.
pub fn last_idx(p: &Prep, ts: i64) -> Option<usize> {
    let k = p.t.partition_point(|&t| t + 3600 <= ts);
    if k == 0 { None } else { Some(k - 1) }
}

fn nan0(x: f64) -> f32 { if x.is_nan() { 0.0 } else if x.is_infinite() { if x > 0.0 { f32::MAX } else { f32::MIN } } else { x as f32 } }

pub fn context(all: &[Prep], ts: i64) -> Vec<f32> {
    let mut out = Vec::with_capacity(nctx());
    for p in all {
        let i = last_idx(p, ts);
        let (c0, vol) = match i { Some(i) => (p.c[i], p.vol[i]), None => (f64::NAN, f64::NAN) };
        for lag in [1i64, 4, 24] {
            let c1 = last_idx(p, ts - lag * 3600).map(|j| p.c[j]).unwrap_or(f64::NAN);
            let v = (c0 / c1).ln() / (vol * (lag as f64).sqrt());
            out.push(nan0(if v.is_nan() { v } else { v.clamp(-6.0, 6.0) }));
        }
    }
    let days = ts.div_euclid(86400);
    let hour = (ts.rem_euclid(86400) / 3600) as f64;
    let dow = ((days + 3).rem_euclid(7)) as f64; // lundi = 0 (1970-01-01 était un jeudi)
    let (hr, wd) = (hour / 24.0 * 2.0 * std::f64::consts::PI, dow / 7.0 * 2.0 * std::f64::consts::PI);
    for x in [hr.sin(), hr.cos(), wd.sin(), wd.cos()] { out.push(x as f32); }
    out
}

/// Exemple du marché `m` pour la tranche qui finit à `slot` (fin de bougie), si la bougie existe (marché ouvert).
pub struct Sample { pub seq: Vec<[f32; NSEQ]>, pub ctx: Vec<f32>, pub mid: usize, pub vol: f64, pub close: f64 }
pub fn sample_at(all: &[Prep], m: usize, slot: i64) -> Option<Sample> {
    let p = &all[m];
    let i = p.t.iter().position(|&t| t + 3600 == slot)?;
    if i < SEQ || !p.vol[i].is_finite() { return None; }
    let seq = p.feats[i + 1 - SEQ..=i].iter().map(|f| {
        let mut a = [0f32; NSEQ];
        for k in 0..NSEQ { a[k] = nan0(f[k]).clamp(-8.0, 8.0); }
        a
    }).collect();
    Some(Sample { seq, ctx: context(all, slot), mid: m, vol: p.vol[i], close: p.c[i] })
}
