//! Module « news » en OBSERVATION seulement : chaque jour, les titres d'actualité des dernières 24 h (Google News RSS)
//! sont notés par Claude (API Anthropic) de −1 (très négatif pour le prix) à +1 (très positif) pour chaque marché.
//! Les notes sont seulement enregistrées (state/news.jsonl) avec le prix du jour : elles ne changent AUCUNE position.
//! Dans quelques mois, `python3 -m neuronal.news_eval` mesurera si elles prévoient quelque chose.
//! Clé : variable d'environnement ANTHROPIC_API_KEY (à mettre dans le tableau de bord de l'hébergeur, jamais dans le code).
//! Modèle : NEWS_MODEL (claude-opus-5-5 par défaut). Coût estimé : quelques centimes par jour.
use crate::http::get;
use crate::markets::MARKETS;
use serde_json::{json, Value};
use std::time::Duration;

/// Requête Google News par marché.
pub fn query(id: &str) -> &'static str {
    match id {
        "btc" => "bitcoin", "eth" => "ethereum", "sol" => "solana crypto", "bnb" => "BNB binance coin",
        "xrp" => "XRP ripple", "nas100" => "nasdaq stocks", "spx" => "S&P 500 stocks", "dow" => "dow jones",
        "gold" => "gold price", "silver" => "silver price", "oil" => "oil price", "eurusd" => "euro dollar ECB Fed",
        _ => "markets",
    }
}

fn unescape(s: &str) -> String {
    let s = s.trim().trim_start_matches("<![CDATA[").trim_end_matches("]]>");
    s.replace("&amp;", "&").replace("&quot;", "\"").replace("&#39;", "'").replace("&apos;", "'").replace("&lt;", "<").replace("&gt;", ">")
}

/// Titres des éléments <item> d'un flux RSS (au plus `n`).
pub fn rss_titles(xml: &str, n: usize) -> Vec<String> {
    xml.split("<item>").skip(1).filter_map(|it| {
        let a = it.find("<title>")? + 7;
        let b = it[a..].find("</title>")? + a;
        Some(unescape(&it[a..b]))
    }).filter(|t| !t.is_empty()).take(n).collect()
}

pub fn headlines(id: &str) -> Vec<String> {
    let q = format!("{} when:1d", query(id)).replace(' ', "+");
    let url = format!("https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en");
    get(&url, 2).map(|b| rss_titles(&String::from_utf8_lossy(&b), 15)).unwrap_or_default()
}

fn schema() -> Value {
    json!({"type": "object", "additionalProperties": false, "required": ["scores"], "properties": {"scores": {"type": "array", "items": {
        "type": "object", "additionalProperties": false, "required": ["market", "score", "confidence", "reason"],
        "properties": {"market": {"type": "string"}, "score": {"type": "number"}, "confidence": {"type": "number"}, "reason": {"type": "string"}}}}}})
}

/// Une note par marché : (marché, note −1…1, confiance 0…1, raison courte).
pub type Score = (String, f64, f64, String);

/// Demande les notes à Claude. Err avec la raison si la clé manque, si l'API refuse ou si la réponse est inutilisable.
pub fn score(news: &[(String, Vec<String>)]) -> Result<Vec<Score>, String> {
    let key = std::env::var("ANTHROPIC_API_KEY").ok().filter(|k| !k.is_empty()).ok_or_else(|| "ANTHROPIC_API_KEY absente".to_string())?;
    let model = std::env::var("NEWS_MODEL").unwrap_or_else(|_| "claude-opus-5-5".into());
    let mut text = String::new();
    for (id, hs) in news {
        text += &format!("\n## {id}\n");
        for h in hs { text += &format!("- {h}\n"); }
    }
    let prompt = format!("Here are news headlines from the last 24 hours for several markets. For each market, rate how these \
        headlines are likely to move its price over the next 5 days: score from -1 (strongly negative) to +1 (strongly positive), \
        0 if neutral or no clear signal. confidence from 0 to 1. reason: one short sentence. Judge only from the headlines given; \
        markets with no headlines get score 0 and confidence 0. Return one entry per market, using the market ids exactly.\n{text}");
    let body = json!({
        "model": model, "max_tokens": 8000,
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema()}},
        "messages": [{"role": "user", "content": prompt}],
    });
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::PlatformVerifier).build())
        .timeout_global(Some(Duration::from_secs(300))).http_status_as_error(false).build().into();
    let mut r = agent.post("https://api.anthropic.com/v1/messages")
        .header("content-type", "application/json").header("x-api-key", &key).header("anthropic-version", "2026-10-21")
        .send(body.to_string()).map_err(|e| e.to_string())?;
    let status = r.status();
    let v: Value = serde_json::from_slice(&r.body_mut().read_to_vec().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if status != 200 { return Err(format!("API {status} : {}", v["error"]["message"].as_str().unwrap_or("?"))); }
    parse(&v)
}

/// Lit la réponse de l'API (blocs de texte, JSON conforme au schéma).
pub fn parse(v: &Value) -> Result<Vec<Score>, String> {
    let stop = v["stop_reason"].as_str().unwrap_or("");
    if stop == "refusal" || stop == "max_tokens" { return Err(format!("réponse incomplète ({stop})")); }
    let text: String = v["content"].as_array().into_iter().flatten()
        .filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    let j: Value = serde_json::from_str(&text).map_err(|e| format!("JSON illisible : {e}"))?;
    let out: Vec<Score> = j["scores"].as_array().ok_or("pas de notes")?.iter().filter_map(|s| Some((
        s["market"].as_str()?.to_string(), s["score"].as_f64()?.clamp(-1.0, 1.0),
        s["confidence"].as_f64()?.clamp(0.0, 1.0), s["reason"].as_str().unwrap_or("").to_string()))).collect();
    if out.is_empty() { return Err("aucune note".into()); }
    Ok(out)
}

/// Passage quotidien : titres → notes → une ligne JSON par marché ajoutée à `path` (avec le jour et le dernier prix).
/// Retourne un court résumé pour Telegram.
pub fn observe(markets: &[usize], closes: &[(usize, f64)], day: i64, path: &str) -> String {
    if std::env::var("ANTHROPIC_API_KEY").map_or(true, |k| k.is_empty()) { return String::new(); }
    let news: Vec<(String, Vec<String>)> = markets.iter().map(|&k| (MARKETS[k].id.to_string(), headlines(MARKETS[k].id))).collect();
    match score(&news) {
        Ok(sc) => {
            let mut lines = String::new();
            for (m, s, c, why) in &sc {
                let close = MARKETS.iter().position(|x| x.id == m).and_then(|k| closes.iter().find(|x| x.0 == k)).map(|x| x.1);
                let n = news.iter().find(|x| &x.0 == m).map_or(0, |x| x.1.len());
                lines += &json!({"day": day, "market": m, "score": s, "confidence": c, "reason": why, "close": close, "headlines": n}).to_string();
                lines.push('\n');
            }
            if let Some(d) = std::path::Path::new(path).parent() { let _ = std::fs::create_dir_all(d); }
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) { let _ = f.write_all(lines.as_bytes()); }
            let top: Vec<String> = sc.iter().filter(|x| x.2 >= 0.5 && x.1.abs() >= 0.3).map(|x| format!("{} {:+.1}", x.0, x.1)).collect();
            format!("\n📰 news (observation, sans effet sur les positions) : {}", if top.is_empty() { "rien de net".into() } else { top.join(", ") })
        }
        Err(e) => { eprintln!("news : {e}"); format!("\n📰 news indisponibles ({e})") }
    }
}
