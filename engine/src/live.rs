//! Bougies 1 h récentes (comme neuronal/live.py). Crypto : Binance (data-api.binance.vision).
//! Autres : Dukascopy (même source qu'à l'entraînement), Yahoo en secours si Dukascopy est en retard.
use crate::features::Bars;
use crate::http::get;
use crate::markets::{duka_div, Market, MARKETS};

fn finish(mut rows: Vec<(i64, f64, f64, f64, f64, f64)>, now: i64) -> Bars {
    rows.sort_by_key(|r| r.0);
    rows.dedup_by_key(|r| r.0);
    let mut b = Bars::default();
    for (t, o, h, l, c, v) in rows.into_iter().filter(|r| r.0 + 3600 <= now) {
        b.t.push(t); b.o.push(o); b.h.push(h); b.l.push(l); b.c.push(c); b.v.push(v);
    }
    b
}

pub fn binance(sym: &str, n: usize) -> Vec<(i64, f64, f64, f64, f64, f64)> {
    let mut rows = Vec::new();
    let mut end: Option<i64> = None;
    while rows.len() < n {
        let url = format!("https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1h&limit=1000{}",
            end.map(|e| format!("&endTime={e}")).unwrap_or_default());
        let Some(b) = get(&url, 4) else { break };
        let Ok(k) = serde_json::from_slice::<Vec<Vec<serde_json::Value>>>(&b) else { break };
        if k.is_empty() { break; }
        let f = |x: &serde_json::Value| x.as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(f64::NAN);
        let mut page: Vec<_> = k.iter().map(|x| (x[0].as_i64().unwrap_or(0) / 1000, f(&x[1]), f(&x[2]), f(&x[3]), f(&x[4]), f(&x[5]))).collect();
        end = Some(k[0][0].as_i64().unwrap_or(0) - 1);
        let full = k.len() == 1000;
        page.extend(rows);
        rows = page;
        if !full { break; }
    }
    rows
}

/// Jour civil (année, mois 1-12) d'un instant Unix, UTC.
pub fn year_month(ts: i64) -> (i64, u32) {
    let z = ts.div_euclid(86400) + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m)
}
/// Instant Unix du 1er du mois, 00:00 UTC.
pub fn month_start(y: i64, m: u32) -> i64 {
    let (y2, m2) = if m <= 2 { (y - 1, m as i64 + 9) } else { (y, m as i64 - 3) };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * m2 + 2) / 5;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146097 + doe - 719468) * 86400
}

/// Bougies Dukascopy : enregistrements de 24 octets (secondes depuis le début du mois, ouverture, clôture, bas, haut, volume).
pub fn parse_bi5(raw: &[u8], base: i64, div: f64) -> Vec<(i64, f64, f64, f64, f64, f64)> {
    raw.chunks_exact(24).filter_map(|r| {
        let i = |k: usize| i32::from_be_bytes(r[k * 4..k * 4 + 4].try_into().unwrap()) as f64 / div;
        let s = i32::from_be_bytes(r[0..4].try_into().unwrap()) as i64;
        let v = f32::from_be_bytes(r[20..24].try_into().unwrap()) as f64;
        (v > 0.0).then(|| (base + s, i(1), i(4), i(3), i(2), v)) // (t, o, h, l, c, v)
    }).collect()
}

pub fn dukascopy(sym: &str, now: i64, months: u32) -> Vec<(i64, f64, f64, f64, f64, f64)> {
    let (mut y, mut m) = year_month(now);
    let mut rows = Vec::new();
    for _ in 0..months {
        let url = format!("https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{:02}/BID_candles_hour_1.bi5", m - 1);
        if let Some(b) = get(&url, 4) {
            let mut raw = Vec::new();
            if !b.is_empty() && lzma_rs::lzma_decompress(&mut &b[..], &mut raw).is_ok() {
                rows.extend(parse_bi5(&raw, month_start(y, m), duka_div(sym)));
            }
        }
        if m == 1 { y -= 1; m = 12 } else { m -= 1 }
        std::thread::sleep(std::time::Duration::from_secs(3)); // Dukascopy limite le débit
    }
    rows
}

pub fn yahoo(sym: &str) -> Vec<(i64, f64, f64, f64, f64, f64)> {
    let url = format!("https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1h&range=60d", sym.replace('=', "%3D"));
    let Some(b) = get(&url, 2) else { return vec![] };
    let Ok(j) = serde_json::from_slice::<serde_json::Value>(&b) else { return vec![] };
    let r = &j["chart"]["result"][0];
    let q = &r["indicators"]["quote"][0];
    let ts = r["timestamp"].as_array().cloned().unwrap_or_default();
    let col = |k: &str, i: usize| q[k][i].as_f64();
    ts.iter().enumerate().filter_map(|(i, t)| {
        let t = t.as_i64()?;
        if t % 3600 != 0 { return None; }
        Some((t, col("open", i)?, col("high", i)?, col("low", i)?, col("close", i)?, col("volume", i)?))
    }).collect()
}

pub fn fetch(m: &Market, now: i64) -> Bars {
    if m.src == "binance" { return finish(binance(m.sym, 1000), now); }
    let mut rows = dukascopy(m.sym, now, 3);
    let late = rows.iter().map(|r| r.0).max().is_none_or(|t| t + 3600 < now - 3 * 3600);
    if late {
        let y = yahoo(m.live_sym);
        if !y.is_empty() { rows = y; }
    }
    finish(rows, now)
}

/// Toutes les bougies terminées avant `now`, dans l'ordre de MARKETS.
pub fn recent(now: i64) -> Vec<Bars> { MARKETS.iter().map(|m| fetch(m, now)).collect() }
