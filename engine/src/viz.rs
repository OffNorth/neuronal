//! Données de l'interface « réseau » du site (/ia.html) : poids des 15 réseaux (arrondis) et, pour chaque marché,
//! les 16 entrées du jour, leur historique récent et le détail de la décision (réseaux, arbres, règle, ajustement).
//! Le site refait le calcul des réseaux dans le navigateur pour animer les neurones avec les vraies valeurs.
use crate::markets::MARKETS;
use crate::swing::{Model, Row, Tensor};
use serde_json::{json, Value};
use std::collections::HashMap;

/// Nombre de jours d'historique des entrées publiés (petites courbes à côté de chaque entrée).
const HIST: usize = 40;

fn r4(v: f64) -> f64 { (v * 1e4).round() / 1e4 }
fn t(x: &Tensor) -> Value { json!({ "shape": x.shape, "data": x.data.iter().map(|&a| r4(a as f64)).collect::<Vec<_>>() }) }

pub fn build(model: &Model, rows: &HashMap<usize, Vec<Row>>, d: i64) -> Value {
    let nets: Vec<Value> = model.mlp.iter().map(|n| {
        let k = |name: &str| t(&n[name]);
        json!({ "emb": k("emb.weight"), "w1": k("net.0.weight"), "b1": k("net.0.bias"), "w2": k("net.3.weight"),
                "b2": k("net.3.bias"), "w3": k("net.5.weight"), "b3": k("net.5.bias") })
    }).collect();
    let fin = |v: f64| if v.is_finite() { r4(v) } else { 0.0 };
    let markets: Vec<Value> = model.markets.iter().filter_map(|&mid| {
        let v = rows.get(&mid)?;
        let end = v.iter().rposition(|r| r.day <= d)?;
        let r = &v[end];
        let dec = model.decide(mid, &r.x);
        let from = (end + 1).saturating_sub(HIST);
        let hist: Vec<Vec<f64>> = v[from..=end].iter().map(|r| r.x.iter().map(|&a| fin(a)).collect()).collect();
        Some(json!({ "id": MARKETS[mid].id, "mid": mid, "day": r.day, "x": r.x.iter().map(|&a| fin(a)).collect::<Vec<_>>(), "hist": hist,
                     "close": v[from..=end].iter().map(|r| r.close).collect::<Vec<_>>(),
                     "mlp": r4(dec.mlp), "gbm": r4(dec.gbm), "base": dec.base, "adj": r4(dec.adj), "pos": r4(dec.pos) }))
    }).collect();
    json!({ "model_date": model.date, "day": d, "feats": model.feats, "lambda": model.lambda, "sd_mlp": model.sd_mlp,
            "sd_gbm": model.sd_gbm, "scale": model.scale, "bias": model.bias, "trees": model.gbm.trees.len(),
            "nets": nets, "markets": markets })
}

pub fn write(path: &str, model: &Model, rows: &HashMap<usize, Vec<Row>>, d: i64) -> Result<(), String> {
    let v = build(model, rows, d);
    std::fs::write(path, serde_json::to_vec(&v).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Le calcul refait côté site (entrées + plongement → 64 → 32 → 1, moyenne des réseaux) doit redonner la sortie du moteur.
    #[test]
    #[ignore] // demande models/swing.json (cargo test -- --ignored)
    fn reseaux_publies_redonnent_la_sortie() {
        let model = Model::load("../models/swing.json").unwrap();
        let mid = model.markets[0];
        let x: Vec<f64> = (0..model.feats.len()).map(|i| (i as f64 * 0.37).sin() * 0.05).collect();
        let row = Row { day: 0, vol: 0.02, close: 1.0, x: x.clone() };
        let rows = HashMap::from([(mid, vec![row])]);
        let v = build(&model, &rows, 0);
        let mut tot = 0.0;
        for n in v["nets"].as_array().unwrap() {
            let g = |k: &str| n[k]["data"].as_array().unwrap().iter().map(|a| a.as_f64().unwrap()).collect::<Vec<_>>();
            let (emb, w1, b1, w2, b2, w3, b3) = (g("emb"), g("w1"), g("b1"), g("w2"), g("b2"), g("w3"), g("b3"));
            let ed = emb.len() / 12;
            let mut inp: Vec<f64> = x.clone();
            inp.extend_from_slice(&emb[mid * ed..(mid + 1) * ed]);
            let lin = |w: &[f64], b: &[f64], a: &[f64]| (0..b.len()).map(|r| b[r] + (0..a.len()).map(|k| w[r * a.len() + k] * a[k]).sum::<f64>()).collect::<Vec<_>>();
            let h1: Vec<f64> = lin(&w1, &b1, &inp).into_iter().map(|a| a.max(0.0)).collect();
            let h2: Vec<f64> = lin(&w2, &b2, &h1).into_iter().map(|a| a.max(0.0)).collect();
            tot += lin(&w3, &b3, &h2)[0];
        }
        let mlp = tot / v["nets"].as_array().unwrap().len() as f64;
        let want = v["markets"][0]["mlp"].as_f64().unwrap();
        assert!((mlp - want).abs() < 2e-3, "{mlp} vs {want}");
    }
}
