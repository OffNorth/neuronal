//! Concordance avec Python (fixture écrite par neuronal/swing_train.py) et essais du carnet paper.
use neuronal::{book, live, swing::{assemble, Model}};
use serde_json::Value;

fn model() -> Model { Model::load("../models/swing.json").expect("modèle : python3 -m neuronal.swing_train") }

fn fixture() -> Value { serde_json::from_str(&std::fs::read_to_string("tests/swing-fixture.json").unwrap()).unwrap() }

fn series(f: &Value) -> Vec<(usize, Vec<i64>, Vec<f64>)> {
    let mut v: Vec<_> = f["closes"].as_object().unwrap().iter().map(|(k, x)| (
        k.parse::<usize>().unwrap(),
        x["day"].as_array().unwrap().iter().map(|d| d.as_i64().unwrap()).collect(),
        x["c"].as_array().unwrap().iter().map(|c| c.as_f64().unwrap()).collect(),
    )).collect();
    v.sort_by_key(|x| x.0);
    v
}

#[test]
fn memes_entrees_et_positions_que_python() {
    let (m, f) = (model(), fixture());
    let rows = assemble(&m, &series(&f));
    let mut worst = 0.0f64;
    for (k, exp) in f["rows"].as_object().unwrap() {
        let got = &rows[&k.parse::<usize>().unwrap()];
        let exp = exp.as_array().unwrap();
        let got = &got[got.len() - exp.len()..];
        for (g, e) in got.iter().zip(exp) {
            let e = e.as_array().unwrap();
            assert_eq!(g.day, e[0].as_f64().unwrap() as i64);
            for (j, x) in g.x.iter().enumerate() {
                let x = if x.is_nan() { 0.0 } else { *x };
                worst = worst.max((x - e[j + 1].as_f64().unwrap()).abs());
            }
        }
    }
    assert!(worst < 1e-6, "entrées : écart {worst}");
    let mut worst_pos = 0.0f64;
    for (k, e) in f["decide"].as_object().unwrap() {
        let mid = k.parse::<usize>().unwrap();
        let last = rows[&mid].last().unwrap();
        assert_eq!(last.day, e["day"].as_i64().unwrap());
        assert!((last.vol - e["vol"].as_f64().unwrap()).abs() < 1e-9);
        let d = m.decide(mid, &last.x);
        assert!((d.mlp - e["mlp"].as_f64().unwrap()).abs() < 1e-5, "réseaux {mid}: {} / {}", d.mlp, e["mlp"]);
        assert!((d.gbm - e["gbm"].as_f64().unwrap()).abs() < 1e-9, "arbres {mid}: {} / {}", d.gbm, e["gbm"]);
        worst_pos = worst_pos.max((d.pos - e["pos"].as_f64().unwrap()).abs());
    }
    assert!(worst_pos < 1e-4, "positions : écart {worst_pos}");
    println!("écart max entrées {worst:.2e}, positions {worst_pos:.2e}");
}

#[test]
fn carnet_paper() {
    let (m, f) = (model(), fixture());
    let rows = assemble(&m, &series(&f));
    let s = book::Settings { capital: 10000.0, risk_pct: 0.2, max_lev: 3.0, band: 0.0 };
    let mut st = book::load("/nonexistent", &s, 0);
    let last = rows.values().map(|r| r.last().unwrap().day).max().unwrap();
    // jour J−1 : ouvre ; jour J : solde et réajuste ; rejouer J ne change rien
    let cut: std::collections::HashMap<_, _> = rows.iter().map(|(k, v)| (*k, v.iter().filter(|r| r.day < last).cloned().collect::<Vec<_>>())).collect();
    let msg = book::step(&mut st, &m, &cut, &s, last - 86400);
    assert!(msg.contains("btc"), "{msg}");
    assert!(st.fees > 0.0 && st.equity < 10000.0);
    let gross: f64 = st.holds.values().map(|h| h.notional.abs()).sum();
    assert!(gross <= 3.0 * st.equity + 1e-6);
    let eq = st.equity;
    book::step(&mut st, &m, &rows, &s, last);
    assert_ne!(st.equity, eq);
    let eq = st.equity;
    book::step(&mut st, &m, &rows, &s, last);
    assert_eq!(st.equity, eq);
    println!("{msg}");
}

#[test]
fn journees_et_bi5() {
    assert_eq!(book::ymd(1_765_411_200), "2025-12-11");
    let rows: Vec<_> = (0..30).map(|h| (1_765_411_200 - 6 * 3600 + h * 3600, 1.0, 1.0, 1.0, h as f64, 1.0)).collect();
    let (d, c) = live::to_daily(rows, 1_765_411_200 + 86400);
    assert_eq!(d, vec![1_765_411_200 - 86400, 1_765_411_200]); // 6 h la veille, 24 h le jour même ; jour suivant (0 h) pas fini
    assert_eq!(c, vec![5.0, 29.0]);
    let mut raw = vec![];
    for (s, v) in [(0i32, 1.0f32), (3600, 0.0)] {
        raw.extend(s.to_be_bytes());
        for p in [1000i32, 2000, 500, 3000] { raw.extend(p.to_be_bytes()); }
        raw.extend(v.to_be_bytes());
    }
    let b = live::parse_bi5(&raw, 100, 1000.0);
    assert_eq!(b.len(), 1);
    assert_eq!(b[0], (100, 1.0, 3.0, 0.5, 2.0, 1.0));
}

#[test]
fn news_rss_et_reponse() {
    use neuronal::news;
    let xml = "<rss><channel><title>x</title><item><title>Gold hits &amp; record - Reuters</title></item><item><title><![CDATA[BTC falls]]></title></item></channel></rss>";
    assert_eq!(news::rss_titles(xml, 10), vec!["Gold hits & record - Reuters", "BTC falls"]);
    let v = serde_json::json!({"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": "..."},
        {"type": "text", "text": "{\"scores\": [{\"market\": \"gold\", \"score\": 1.4, \"confidence\": 0.8, \"reason\": \"record\"}]}"}]});
    let s = news::parse(&v).unwrap();
    assert_eq!(s[0].0, "gold"); assert_eq!(s[0].1, 1.0);
    assert!(news::parse(&serde_json::json!({"stop_reason": "refusal", "content": []})).is_err());
}

#[test]
fn raccord_sans_saut() {
    let base = (vec![1, 2, 3], vec![100.0, 101.0, 102.0]);
    let ext = (vec![2, 3, 4, 5], vec![50.0, 51.0, 52.0, 51.0]);
    let (d, c) = live::splice(base, ext);
    assert_eq!(d, vec![1, 2, 3, 4, 5]);
    assert!((c[3] - 102.0 * 52.0 / 51.0).abs() < 1e-9 && (c[4] - 102.0 * 51.0 / 51.0).abs() < 1e-9);
}

#[test]
#[ignore]
fn binance_en_direct() {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let (d, c) = live::binance_daily("BTCUSDT", now);
    assert!(d.len() >= 900 && c.iter().all(|x| *x > 0.0));
    assert_eq!(*d.last().unwrap(), now.div_euclid(86400) * 86400 - 86400);
}
