//! Clôtures journalières récentes (jour UTC, clôture à 00 h), comme neuronal/swing.py.
//! Crypto : bougies 1 jour de Binance (data-api.binance.vision). Autres : bougies 1 h de Dukascopy (même source qu'à
//! l'entraînement), regroupées par jour (au moins 4 heures d'échange) ; les mois terminés sont gardés en cache sur disque.
use crate::http::get;
use crate::markets::{duka_div, Market};

/// (jours, clôtures) des jours terminés avant `now`.
pub type Daily = (Vec<i64>, Vec<f64>);

pub fn binance_daily(sym: &str, now: i64) -> Daily {
    let url = format!("https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1d&limit=1000");
    let Some(b) = get(&url, 4) else { return (vec![], vec![]) };
    let Ok(k) = serde_json::from_slice::<Vec<Vec<serde_json::Value>>>(&b) else { return (vec![], vec![]) };
    k.iter().filter_map(|x| {
        let t = x[0].as_i64()? / 1000;
        let c = x[4].as_str()?.parse::<f64>().ok()?;
        (t + 86400 <= now && c > 0.0).then_some((t, c))
    }).unzip()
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

/// Bougies 1 h Dukascopy d'un mois (index 0-11 dans l'adresse) ; cache disque pour les mois finis depuis plus de 2 jours.
type Bar = (i64, f64, f64, f64, f64, f64);

/// Lecture avec cache disque : Ok(Some(octets)), Ok(None) si le fichier n'existe pas (404), Err si échec réseau.
/// `keep` : la réponse est définitive (période terminée) et peut être gardée ; un 404 gardé devient un fichier vide.
fn cached(url: &str, path: &str, keep: bool) -> Result<Option<Vec<u8>>, ()> {
    if keep { if let Ok(b) = std::fs::read(path) { return Ok(if b.is_empty() { None } else { Some(b) }); } }
    let r = crate::http::fetch(url, 6);
    std::thread::sleep(std::time::Duration::from_secs(3)); // Dukascopy limite le débit
    if let (Ok(b), true) = (&r, keep) {
        if let Some(d) = std::path::Path::new(path).parent() { let _ = std::fs::create_dir_all(d); }
        let _ = std::fs::write(path, b.as_deref().unwrap_or(&[]));
    }
    r
}

fn unpack(b: &[u8], base: i64, sym: &str) -> Option<Vec<Bar>> {
    let mut raw = Vec::new();
    if b.is_empty() { return Some(vec![]); }
    lzma_rs::lzma_decompress(&mut &b[..], &mut raw).ok()?;
    Some(parse_bi5(&raw, base, duka_div(sym)))
}

/// Bougies 1 h Dukascopy d'un mois. Le fichier mensuel n'est publié qu'après la fin du mois : sinon, fichiers
/// journaliers de bougies 1 min (publiés le lendemain), regroupés par heure. None si une partie n'a pas pu être lue
/// (l'historique serait troué : le marché est alors laissé de côté ce tour-ci).
fn duka_month(sym: &str, y: i64, m: u32, now: i64, cache: &str) -> Option<Vec<Bar>> {
    let start = month_start(y, m);
    let next = if m == 12 { month_start(y + 1, 1) } else { month_start(y, m + 1) };
    let url = format!("https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{:02}/BID_candles_hour_1.bi5", m - 1);
    match cached(&url, &format!("{cache}/{sym}-{y}-{m:02}.bi5"), next + 2 * 86400 < now) {
        Ok(Some(b)) => return unpack(&b, start, sym),
        Err(()) => return None,
        Ok(None) => {}
    }
    let mut mins: Vec<Bar> = vec![];
    let mut d = start;
    while d < next && d + 86400 <= now {
        let day = (d - start) / 86400 + 1;
        let url = format!("https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{:02}/{day:02}/BID_candles_min_1.bi5", m - 1);
        match cached(&url, &format!("{cache}/{sym}-{y}-{m:02}-{day:02}.bi5"), d + 2 * 86400 < now) {
            Ok(Some(b)) => mins.extend(unpack(&b, d, sym)?),
            Ok(None) => {}
            Err(()) => return None,
        }
        d += 86400;
    }
    let mut hours: Vec<Bar> = vec![];
    for r in mins {
        let h = r.0.div_euclid(3600) * 3600;
        match hours.last_mut() {
            Some(b) if b.0 == h => { b.2 = b.2.max(r.2); b.3 = b.3.min(r.3); b.4 = r.4; b.5 += r.5; }
            _ => hours.push((h, r.1, r.2, r.3, r.4, r.5)),
        }
    }
    Some(hours)
}

/// Regroupe des bougies 1 h (t = ouverture) en clôtures journalières : jour = date de l'ouverture, au moins 4 bougies.
pub fn to_daily(mut rows: Vec<(i64, f64, f64, f64, f64, f64)>, now: i64) -> Daily {
    rows.sort_by_key(|r| r.0);
    rows.dedup_by_key(|r| r.0);
    let (mut days, mut cl): Daily = (vec![], vec![]);
    let mut i = 0;
    while i < rows.len() {
        let d = rows[i].0.div_euclid(86400) * 86400;
        let mut j = i;
        while j < rows.len() && rows[j].0.div_euclid(86400) * 86400 == d { j += 1; }
        if j - i >= 4 && d + 86400 <= now { days.push(d); cl.push(rows[j - 1].4); }
        i = j;
    }
    (days, cl)
}

pub fn dukascopy_daily(sym: &str, now: i64, months: u32, cache: &str) -> Daily {
    let (mut y, mut m) = year_month(now);
    let mut rows = Vec::new();
    for _ in 0..months {
        match duka_month(sym, y, m, now, cache) {
            Some(r) => rows.extend(r),
            None => { eprintln!("{sym} {y}-{m:02} illisible : marché ignoré ce tour-ci"); return (vec![], vec![]); }
        }
        if m == 1 { y -= 1; m = 12 } else { m -= 1 }
    }
    to_daily(rows, now)
}

/// Clôtures journalières d'un marché (environ 20 mois pour les marchés Dukascopy, 1000 jours pour la crypto).
pub fn fetch(m: &Market, now: i64, cache: &str) -> Daily {
    if m.src == "binance" { binance_daily(m.sym, now) } else { dukascopy_daily(m.sym, now, 20, cache) }
}
