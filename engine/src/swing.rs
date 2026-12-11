//! « Règle + ajustement IA » : entrées journalières, ensemble réseaux + arbres, position voulue.
//! Mêmes calculs que neuronal/swing.py (assemble) et neuronal/swing_train.py (decide) — vérifié par tests/swing.rs.
use serde::Deserialize;
use std::collections::HashMap;

pub const CTX: [&str; 3] = ["m5", "m20", "m120"];

#[derive(Deserialize)]
pub struct Tensor { pub shape: Vec<usize>, pub data: Vec<f32> }

#[derive(Deserialize)]
pub struct Tree {
    pub value: Vec<f64>, pub feat: Vec<usize>, pub thr: Vec<f64>, pub miss_left: Vec<u8>, pub left: Vec<usize>,
    pub right: Vec<usize>, pub leaf: Vec<u8>, pub cat: Vec<u8>, pub bitset: Vec<usize>, pub bitsets: Vec<Vec<u64>>,
}

#[derive(Deserialize)]
pub struct Gbm { pub baseline: f64, pub trees: Vec<Tree> }

#[derive(Deserialize)]
pub struct Model {
    pub feats: Vec<String>, pub lags: Vec<usize>, pub lambda: f64, pub sd_mlp: f64, pub sd_gbm: f64, pub scale: f64,
    pub bias: Vec<f64>, pub mlp: Vec<HashMap<String, Tensor>>, pub gbm: Gbm, pub date: String, pub markets: Vec<usize>,
}

impl Model {
    pub fn load(path: &str) -> Result<Model, String> {
        let s = std::fs::read(path).map_err(|e| e.to_string())?;
        serde_json::from_slice(&s).map_err(|e| e.to_string())
    }

    fn linear(w: &Tensor, b: &Tensor, x: &[f32]) -> Vec<f32> {
        let (o, i) = (w.shape[0], w.shape[1]);
        (0..o).map(|r| b.data[r] + (0..i).map(|k| w.data[r * i + k] * x[k]).sum::<f32>()).collect()
    }

    /// Moyenne des réseaux (Linear 64 → ReLU → Linear 32 → ReLU → Linear 1, plongement du marché en 4 dimensions).
    pub fn mlp(&self, mid: usize, x: &[f32]) -> f64 {
        let mut tot = 0.0;
        for n in &self.mlp {
            let e = &n["emb.weight"];
            let mut v = x.to_vec();
            v.extend_from_slice(&e.data[mid * e.shape[1]..(mid + 1) * e.shape[1]]);
            let relu = |v: Vec<f32>| v.into_iter().map(|a| a.max(0.0)).collect::<Vec<_>>();
            let h = relu(Self::linear(&n["net.0.weight"], &n["net.0.bias"], &v));
            let h = relu(Self::linear(&n["net.3.weight"], &n["net.3.bias"], &h));
            tot += Self::linear(&n["net.5.weight"], &n["net.5.bias"], &h)[0] as f64;
        }
        tot / self.mlp.len() as f64
    }

    /// Arbres (HistGradientBoosting de scikit-learn) : colonne 0 = numéro du marché (catégorie), puis les entrées.
    pub fn gbm(&self, mid: usize, x: &[f32]) -> f64 {
        let row: Vec<f64> = std::iter::once(mid as f64).chain(x.iter().map(|&a| a as f64)).collect();
        let mut out = self.gbm.baseline;
        for t in &self.gbm.trees {
            let mut i = 0;
            while t.leaf[i] == 0 {
                let v = row[t.feat[i]];
                let left = if v.is_nan() { t.miss_left[i] == 1 } else if t.cat[i] == 1 {
                    let c = v as usize;
                    c < 256 && (t.bitsets[t.bitset[i]][c / 32] >> (c % 32)) & 1 == 1
                } else { v <= t.thr[i] };
                i = if left { t.left[i] } else { t.right[i] };
            }
            out += t.value[i];
        }
        out
    }

    /// Position voulue (en unités de risque quotidien) : règle (1 + signe(m20)) / 2, plus λ × ajustement borné.
    pub fn decide(&self, mid: usize, x: &[f64]) -> Decision {
        let xf: Vec<f32> = x.iter().map(|&a| if a.is_finite() { a as f32 } else { 0.0 }).collect();
        let (a, b) = (self.mlp(mid, &xf), self.gbm(mid, &xf));
        let mix = a / self.sd_mlp + b / self.sd_gbm;
        let adj = ((mix - self.bias[mid]) / self.scale / 2.0).clamp(-1.0, 1.0);
        let m20 = xf[self.feats.iter().position(|f| f == "m20").unwrap()] as f64;
        let base = (1.0 + if m20 > 0.0 { 1.0 } else if m20 < 0.0 { -1.0 } else { 0.0 }) / 2.0;
        Decision { pos: (base + self.lambda * adj).clamp(-1.0, 1.5), base, adj, mlp: a, gbm: b }
    }
}

pub struct Decision { pub pos: f64, pub base: f64, pub adj: f64, pub mlp: f64, pub gbm: f64 }

/// Écart type pondéré exponentiellement (comme pandas ewm(span, min_periods).std(), adjust=True, sans biais).
fn ewm_std(r: &[f64], span: f64, min_periods: usize) -> Vec<f64> {
    let a = 2.0 / (span + 1.0);
    let (mut sw, mut sw2, mut sx, mut sxx, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    r.iter().map(|&x| {
        sw *= 1.0 - a; sw2 *= (1.0 - a) * (1.0 - a); sx *= 1.0 - a; sxx *= 1.0 - a;
        if x.is_finite() { sw += 1.0; sw2 += 1.0; sx += x; sxx += x * x; n += 1; }
        let mean = sx / sw;
        let den = sw * sw - sw2;
        if n < min_periods.max(1) || den <= 0.0 { return f64::NAN; }
        ((sxx / sw - mean * mean).max(0.0) * sw * sw / den).sqrt()
    }).collect()
}

fn roll(c: &[f64], i: usize, w: usize, minp: usize, max: bool) -> f64 {
    let lo = (i + 1).saturating_sub(w);
    if i + 1 - lo < minp { return f64::NAN; }
    c[lo..=i].iter().copied().fold(if max { f64::MIN } else { f64::MAX }, if max { f64::max } else { f64::min })
}

/// Une ligne d'entrées : jour, volatilité quotidienne, entrées du modèle (dans l'ordre de `feats`).
#[derive(Clone, Debug)]
pub struct Row { pub day: i64, pub vol: f64, pub close: f64, pub x: Vec<f64> }

/// Entrées de chaque marché {numéro: (jours, clôtures)} ; contexte = moyenne de m5 / m20 / m120 des marchés présents ce jour.
pub fn assemble(model: &Model, series: &[(usize, Vec<i64>, Vec<f64>)]) -> HashMap<usize, Vec<Row>> {
    let nf = model.feats.len();
    let col = |name: &str| model.feats.iter().position(|f| f == name);
    let mut out: HashMap<usize, Vec<Row>> = HashMap::new();
    let mut ctx: HashMap<i64, [(f64, usize); 3]> = HashMap::new();
    for (mid, days, c) in series {
        let n = c.len();
        let r: Vec<f64> = (0..n).map(|i| if i == 0 { f64::NAN } else { (c[i] / c[i - 1]).ln() }).collect();
        let vol = ewm_std(&r, 60.0, 40);
        let v10 = ewm_std(&r, 10.0, 0);
        let mut rows = Vec::new();
        for i in 60..n {
            let mut x = vec![f64::NAN; nf];
            let clip = |v: f64| if v.is_nan() { v } else { v.clamp(-8.0, 8.0) };
            for &l in &model.lags {
                if let Some(k) = col(&format!("m{l}")) {
                    x[k] = clip(if i >= l { (c[i] / c[i - l]).ln() / (vol[i] * (l as f64).sqrt()) } else { f64::NAN });
                }
            }
            if let Some(k) = col("vr") { x[k] = clip(v10[i] / vol[i]); }
            if let Some(k) = col("dd") { x[k] = clip((c[i] / roll(c, i, 250, 60, true)).ln() / vol[i]); }
            if let Some(k) = col("up") { x[k] = clip((c[i] / roll(c, i, 250, 60, false)).ln() / vol[i]); }
            let e = ctx.entry(days[i]).or_insert([(0.0, 0); 3]);
            for (j, name) in CTX.iter().enumerate() {
                let v = x[col(name).unwrap()];
                if !v.is_nan() { e[j].0 += v; e[j].1 += 1; }
            }
            rows.push(Row { day: days[i], vol: vol[i], close: c[i], x });
        }
        out.insert(*mid, rows);
    }
    for rows in out.values_mut() {
        for row in rows.iter_mut() {
            let e = ctx[&row.day];
            for (j, name) in CTX.iter().enumerate() {
                if let Some(k) = col(&format!("all_{name}")) { row.x[k] = if e[j].1 > 0 { e[j].0 / e[j].1 as f64 } else { f64::NAN }; }
            }
        }
        rows.retain(|r| r.vol.is_finite());
    }
    out
}
