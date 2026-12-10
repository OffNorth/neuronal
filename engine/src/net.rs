//! Réseau de neurones (GRU + contexte + profil du marché), poids exportés depuis PyTorch (models/neuronal-weights.json).
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
pub struct Tensor { pub shape: Vec<usize>, pub data: Vec<f32> }
#[derive(Deserialize)]
pub struct Model { pub threshold: f64, pub date: String, pub nets: Vec<HashMap<String, Tensor>> }

impl Model {
    pub fn load(path: &str) -> Result<Model, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path} : {e}"))?;
        serde_json::from_str(&s).map_err(|e| format!("{path} : {e}"))
    }
    /// Moyenne des réseaux (un par tirage) : prévision du mouvement des 4 h suivantes, en écarts types.
    pub fn predict(&self, seq: &[[f32; 4]], ctx: &[f32], mid: usize) -> f64 {
        self.nets.iter().map(|w| forward(w, seq, ctx, mid) as f64).sum::<f64>() / self.nets.len() as f64
    }
}

fn get<'a>(w: &'a HashMap<String, Tensor>, k: &str) -> &'a Tensor { w.get(k).unwrap_or_else(|| panic!("poids manquant : {k}")) }
/// y = W x + b (W : [out, in])
fn lin(w: &Tensor, b: &[f32], x: &[f32]) -> Vec<f32> {
    let (o, i) = (w.shape[0], w.shape[1]);
    (0..o).map(|r| b[r] + w.data[r * i..(r + 1) * i].iter().zip(x).map(|(a, c)| a * c).sum::<f32>()).collect()
}
fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

pub fn forward(w: &HashMap<String, Tensor>, seq: &[[f32; 4]], ctx: &[f32], mid: usize) -> f32 {
    let (wi, wh) = (get(w, "gru.weight_ih_l0"), get(w, "gru.weight_hh_l0"));
    let (bi, bh) = (&get(w, "gru.bias_ih_l0").data, &get(w, "gru.bias_hh_l0").data);
    let hid = wh.shape[1];
    let mut h = vec![0f32; hid];
    for x in seq {
        let gi = lin(wi, bi, x);
        let gh = lin(wh, bh, &h);
        h = (0..hid).map(|k| {
            let r = sig(gi[k] + gh[k]);
            let z = sig(gi[hid + k] + gh[hid + k]);
            let n = (gi[2 * hid + k] + r * gh[2 * hid + k]).tanh();
            (1.0 - z) * n + z * h[k]
        }).collect();
    }
    let c: Vec<f32> = lin(get(w, "ctx.0.weight"), &get(w, "ctx.0.bias").data, ctx).into_iter().map(|v| v.max(0.0)).collect();
    let emb = get(w, "emb.weight");
    let e = &emb.data[mid * emb.shape[1]..(mid + 1) * emb.shape[1]];
    let x: Vec<f32> = h.iter().chain(c.iter()).chain(e.iter()).copied().collect();
    let x: Vec<f32> = lin(get(w, "head.0.weight"), &get(w, "head.0.bias").data, &x).into_iter().map(|v| v.max(0.0)).collect();
    lin(get(w, "head.3.weight"), &get(w, "head.3.bias").data, &x)[0]
}
