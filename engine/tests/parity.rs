//! Le moteur Rust doit donner les mêmes entrées et les mêmes prévisions que Python (fichier généré par
//! `python3 -m neuronal.parity`), et le paper trading doit ouvrir puis fermer les positions.
use neuronal::features::{prepare, sample_at, Bars};
use neuronal::markets::{index_of, MARKETS};
use neuronal::net::Model;
use neuronal::paper;
use serde_json::Value;

fn fixture() -> (Vec<Bars>, Value, Model) {
    let fx: Value = serde_json::from_str(&std::fs::read_to_string("tests/fixture.json").unwrap()).unwrap();
    let col = |m: &str, c: &str| -> Vec<f64> { fx["bars"][m][c].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
    let bars = MARKETS.iter().map(|m| Bars {
        t: col(m.id, "t").iter().map(|&x| x as i64).collect(),
        o: col(m.id, "o"), h: col(m.id, "h"), l: col(m.id, "l"), c: col(m.id, "c"), v: col(m.id, "v"),
    }).collect();
    let model: Model = serde_json::from_value(fx["weights"].clone()).unwrap();
    (bars, fx, model)
}

#[test]
fn memes_entrees_et_previsions_que_python() {
    let (bars, fx, model) = fixture();
    let all: Vec<_> = bars.iter().map(prepare).collect();
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 60);
    let mut worst = 0f64;
    for c in cases {
        let mi = index_of(c["market"].as_str().unwrap()).unwrap();
        let x = sample_at(&all, mi, c["slot"].as_i64().unwrap()).expect("exemple manquant");
        let py = |k: &str| -> Vec<f64> { c[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect() };
        for (a, b) in x.ctx.iter().zip(py("ctx")) { assert!((*a as f64 - b).abs() < 1e-4, "contexte {a} ≠ {b}"); }
        for (a, b) in x.seq.last().unwrap().iter().zip(py("seq_last")) { assert!((*a as f64 - b).abs() < 1e-4, "séquence {a} ≠ {b}"); }
        assert!((x.vol / c["vol"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        let d = (model.predict(&x.seq, &x.ctx, mi) - c["pred"].as_f64().unwrap()).abs();
        worst = worst.max(d);
    }
    println!("écart maximal des prévisions Rust / Python : {worst:e}");
    assert!(worst < 1e-5);
}

#[test]
fn paper_ouvre_puis_ferme() {
    let (bars, _, mut model) = fixture();
    for w in model.nets.iter_mut() { w.get_mut("head.3.bias").unwrap().data[0] += 5.0; } // prévision forte → achat
    model.threshold = 0.1;
    let s = paper::Settings { capital: 10000.0, risk_pct: 0.5, max_lev: 3.0 };
    let end = bars[0].t[bars[0].t.len() - 1] + 3600;
    let slot = (end - 8 * 3600).div_euclid(4 * 3600) * 4 * 3600;
    let cut = |until: i64| -> Vec<Bars> { bars.iter().map(|b| {
        let n = b.t.iter().filter(|&&t| t + 3600 <= until).count();
        Bars { t: b.t[..n].to_vec(), o: b.o[..n].to_vec(), h: b.h[..n].to_vec(), l: b.l[..n].to_vec(), c: b.c[..n].to_vec(), v: b.v[..n].to_vec() }
    }).collect() };
    let mut st = paper::load("/nonexistent/x.json", &s, slot);
    let (msgs, _) = paper::step(&mut st, &cut(slot), &model, &s, slot + 60);
    let open = st.open.len();
    assert!(open >= 5, "positions ouvertes : {open}"); // au moins les 5 crypto (24 h/24)
    assert!(msgs.iter().any(|m| m.contains("ACHAT")));
    model.threshold = 99.0;
    let later = slot + 4 * 3600;
    paper::step(&mut st, &cut(later), &model, &s, later + 60);
    assert_eq!(st.open.len(), 0);
    assert_eq!(st.closed.len(), open);
    let total: f64 = st.closed.iter().map(|p| p.pnl.unwrap()).sum();
    assert!((st.equity - 10000.0 - total).abs() < 0.05);
}

#[test]
fn dates_et_bi5() {
    use neuronal::live::{month_start, parse_bi5, year_month};
    assert_eq!(month_start(2026, 12), 1796083200);
    assert_eq!(year_month(1796083200 + 86400 * 9), (2026, 12));
    assert_eq!(year_month(month_start(2024, 2) + 86400 * 28), (2024, 2)); // 29 février
    let mut r = vec![];
    for x in [3600i32, 2000_000, 2010_000, 1990_000, 2020_000] { r.extend(x.to_be_bytes()); }
    r.extend(5.0f32.to_be_bytes());
    let b = parse_bi5(&r, 1000, 1000.0);
    assert_eq!(b, vec![(4600, 2000.0, 2020.0, 1990.0, 2010.0, 5.0)]);
}

/// Réseau requis : `cargo test --release -- --ignored`
#[test]
#[ignore]
fn binance_en_direct() {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let b = neuronal::live::fetch(&MARKETS[0], now);
    println!("btc : {} bougies, dernière à {} (il y a {} min), clôture {}", b.t.len(), b.t.last().unwrap(), (now - b.t.last().unwrap()) / 60, b.c.last().unwrap());
    assert!(b.t.len() >= 900 && now - b.t.last().unwrap() < 2 * 3600);
    assert!(b.t.windows(2).all(|w| w[1] - w[0] == 3600));
}
