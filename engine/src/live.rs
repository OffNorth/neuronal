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

/// Budget de téléchargement Dukascopy (minutes depuis le lancement, env DUKA_BUDGET_MIN, 35 par défaut). Dukascopy
/// freine fortement les serveurs GitHub : sans limite, le passage dépasse l'heure et s'arrête sans rien enregistrer.
/// Une fois le budget épuisé, seuls les fichiers déjà en cache sont lus ; le cache se remplit d'un passage à l'autre.
static BUDGET_START: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// Démarre le budget de téléchargement (appelé au début de chaque passage).
pub fn start_budget() {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    BUDGET_START.store(now, std::sync::atomic::Ordering::Relaxed);
}

fn out_of_time() -> bool {
    let t0 = BUDGET_START.load(std::sync::atomic::Ordering::Relaxed);
    if t0 == 0 { return false; }
    let min: f64 = std::env::var("DUKA_BUDGET_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(35.0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    (now - t0) as f64 > min * 60.0
}

/// Lecture avec cache disque : Ok(Some(octets)), Ok(None) si le fichier n'existe pas (404), Err si échec réseau.
/// `keep` : la réponse est définitive (période terminée) et peut être gardée ; un 404 gardé devient un fichier vide.
fn cached(url: &str, path: &str, keep: bool) -> Result<Option<Vec<u8>>, ()> {
    if keep { if let Ok(b) = std::fs::read(path) { return Ok(if b.is_empty() { None } else { Some(b) }); } }
    if out_of_time() { return Err(()); } // budget dépassé : le reste sera téléchargé au passage suivant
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

/// Bougies 1 h Yahoo (contrats à terme) des 90 derniers jours — secours pour le mois en cours.
pub fn yahoo_hourly(sym: &str) -> Vec<Bar> {
    let url = format!("https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1h&range=90d", sym.replace('=', "%3D"));
    let Some(b) = get(&url, 3) else { return vec![] };
    let Ok(j) = serde_json::from_slice::<serde_json::Value>(&b) else { return vec![] };
    let r = &j["chart"]["result"][0];
    let q = &r["indicators"]["quote"][0];
    let ts = r["timestamp"].as_array().cloned().unwrap_or_default();
    let col = |k: &str, i: usize| q[k][i].as_f64();
    ts.iter().enumerate().filter_map(|(i, t)| {
        let t = t.as_i64()?.div_euclid(3600) * 3600;
        Some((t, col("open", i)?, col("high", i)?, col("low", i)?, col("close", i)?, col("volume", i).unwrap_or(1.0)))
    }).collect()
}

/// Prolonge une série par une autre, mise à l'échelle sur leur dernier jour commun (pas de saut de prix au raccord).
pub fn splice(base: Daily, ext: Daily) -> Daily {
    let (mut days, mut c) = base;
    let Some(i) = days.iter().rposition(|d| ext.0.contains(d)) else { return (days, c) };
    let j = ext.0.iter().position(|d| *d == days[i]).unwrap();
    let k = c[i] / ext.1[j];
    days.truncate(i + 1); c.truncate(i + 1);
    for (d, x) in ext.0[j + 1..].iter().zip(&ext.1[j + 1..]) { days.push(*d); c.push(x * k); }
    (days, c)
}

/// Clôtures Dukascopy sur `months` mois. Si le mois en cours (ou le précédent) ne peut pas être lu, la fin est
/// complétée par Yahoo, raccordée sur le dernier jour commun. Vide si un mois plus ancien manque.
pub fn dukascopy_daily(sym: &str, live_sym: &str, now: i64, months: u32, cache: &str) -> Daily {
    let (y0, m0) = year_month(now);
    let mut ym: Vec<(i64, u32)> = vec![];
    let (mut y, mut m) = (y0, m0);
    for _ in 0..months { ym.push((y, m)); if m == 1 { y -= 1; m = 12 } else { m -= 1 } }
    ym.reverse();
    // Tous les mois sont demandés, même après un échec (ils restent en cache pour le passage suivant). On garde la suite
    // continue de mois la plus récente ; un mois ancien illisible coupe l'historique avant lui (il en faut ≥ MIN_DAYS).
    let got: Vec<Option<Vec<Bar>>> = ym.iter().map(|&(y, m)| duka_month(sym, y, m, now, cache)).collect();
    let n = got.len();
    let first = got.iter().enumerate().rev().find(|(i, g)| g.is_none() && *i + 2 < n).map_or(0, |(i, _)| i + 1);
    if first > 0 { let (y, m) = ym[first - 1]; eprintln!("{sym} {y}-{m:02} illisible : historique pris à partir du mois suivant"); }
    let mut rows = Vec::new();
    for g in got[first..n.saturating_sub(2)].iter().flatten() { rows.extend(g.iter().cloned()); }
    let recent_ok = got[n.saturating_sub(2)..].iter().all(|g| g.is_some());
    let daily = if recent_ok {
        for g in got[n.saturating_sub(2)..].iter().flatten() { rows.extend(g.iter().cloned()); }
        to_daily(rows, now)
    } else {
        for g in got[n.saturating_sub(2)..].iter() { match g { Some(r) => rows.extend(r.iter().cloned()), None => break } }
        let yh = to_daily(yahoo_hourly(live_sym), now);
        eprintln!("{sym} mois récent illisible : fin complétée par Yahoo ({live_sym}, {} jours)", yh.0.len());
        splice(to_daily(rows, now), yh)
    };
    if daily.0.len() < MIN_DAYS { eprintln!("{sym} : {} jours seulement, marché ignoré ce tour-ci", daily.0.len()); return (vec![], vec![]); }
    daily
}

/// Jours d'historique continu nécessaires (rendement sur 250 jours + marge pour la volatilité).
const MIN_DAYS: usize = 300;

/// Clôtures journalières d'un marché (environ 20 mois pour les marchés Dukascopy, 1000 jours pour la crypto).
pub fn fetch(m: &Market, now: i64, cache: &str) -> Daily {
    if m.src == "binance" { binance_daily(m.sym, now) } else { dukascopy_daily(m.sym, m.live_sym, now, 20, cache) }
}
