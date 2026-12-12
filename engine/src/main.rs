//! neuronal [--once] [--model models/swing.json] [--state state/swing.json] [--cache state/cache]
//! Chaque heure : si la journée d'hier n'est pas encore décidée, lit les clôtures journalières ; décide quand tous les
//! marchés attendus ont leur clôture d'hier (crypto tous les jours, autres en semaine), au plus tard à 06 h UTC.
//! Telegram (facultatif) : variables d'environnement TELEGRAM_TOKEN et TELEGRAM_CHAT_ID.
use neuronal::{book, http, live, markets::MARKETS, news, swing::{self, Model}, tom};
use std::time::{SystemTime, UNIX_EPOCH};

fn now() -> i64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 }

fn tg(text: &str) {
    println!("{text}");
    let (Ok(tok), Ok(chat)) = (std::env::var("TELEGRAM_TOKEN"), std::env::var("TELEGRAM_CHAT_ID")) else { return };
    if tok.is_empty() || chat.is_empty() { return }
    let url = format!("https://api.telegram.org/bot{tok}/sendMessage");
    if let Err(e) = http::post_form(&url, &[("chat_id", &chat), ("text", text), ("parse_mode", "HTML"), ("disable_web_page_preview", "true")]) {
        eprintln!("Telegram indisponible : {e}");
    }
}

fn env_f(k: &str, d: f64) -> f64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| default.to_string())
}

fn main() {
    let once = std::env::args().any(|a| a == "--once");
    let (model_path, state_path, cache) = (arg("--model", "models/swing.json"), arg("--state", "state/swing.json"), arg("--cache", "state/cache"));
    let model = match Model::load(&model_path) {
        Ok(m) => m,
        Err(e) => { eprintln!("modèle introuvable ({e}) : lancer d'abord python3 -m neuronal.swing_train"); std::process::exit(1) }
    };
    let s = book::Settings::from_env();
    if !once || !std::path::Path::new(&state_path).exists() { // en --once (GitHub Actions), seulement au tout premier passage
        tg(&format!("🤖 IA « règle + ajustement » démarrée (paper, Rust) · modèle du {} · {} marchés · 1 décision par jour",
            model.date, model.markets.len()));
    }
    loop {
        let t = now();
        let d = t.div_euclid(86400) * 86400 - 86400; // hier
        let mut st = book::load(&state_path, &s, t);
        if st.last_day < d {
            live::start_budget();
            let series: Vec<(usize, Vec<i64>, Vec<f64>)> = model.markets.iter().map(|&k| {
                let (days, c) = live::fetch(&MARKETS[k], t, &cache);
                (k, days, c)
            }).collect();
            let weekday = (d / 86400 + 3).rem_euclid(7) < 5;
            let missing: Vec<&str> = series.iter()
                .filter(|(k, days, _)| (MARKETS[*k].src == "binance" || weekday) && days.last() != Some(&d))
                .map(|(k, _, _)| MARKETS[*k].id).collect();
            if missing.is_empty() || t >= d + 86400 + 6 * 3600 {
                let rows = swing::assemble(&model, &series);
                let msg = book::step(&mut st, &model, &rows, &s, d);
                // interface « réseau » du site : poids des réseaux + entrées et détail de la décision de chaque marché
                let viz_path = std::path::Path::new(&state_path).with_file_name("net.json").to_string_lossy().to_string();
                if let Err(e) = neuronal::viz::write(&viz_path, &model, &rows, d) { eprintln!("net.json non enregistré : {e}"); }
                // compte à part « tournant du mois » (S&P 500 + Nasdaq 100)
                let tom_path = std::path::Path::new(&state_path).with_file_name("tom.json").to_string_lossy().to_string();
                let tom_s = book::Settings { capital: env_f("TOM_CAPITAL", s.capital), ..book::Settings::from_env() };
                let mut ts = book::load(&tom_path, &tom_s, t);
                let tom_msg = tom::step(&mut ts, &rows, &tom_s, env_f("TOM_RISK_PCT", 0.5), d);
                if let Err(e) = book::save(&tom_path, &ts) { eprintln!("état tournant du mois non enregistré : {e}"); }
                let late = if missing.is_empty() { String::new() } else { format!("\nsans clôture d'hier (position gardée) : {}", missing.join(", ")) };
                if let Err(e) = book::save(&state_path, &st) { eprintln!("état non enregistré : {e}"); }
                let closes: Vec<(usize, f64)> = rows.iter().filter_map(|(k, v)| v.last().map(|r| (*k, r.close))).collect();
                let news_path = std::path::Path::new(&state_path).with_file_name("news.jsonl");
                let obs = news::observe(&model.markets, &closes, d, &news_path.to_string_lossy());
                tg(&format!("🤖 <b>IA règle + ajustement</b>\n{msg}{late}{tom_msg}{obs}"));
            } else {
                println!("{} : en attente des clôtures de {}", book::ymd(d), missing.join(", "));
            }
        }
        if once { break; }
        let t = now();
        std::thread::sleep(std::time::Duration::from_secs((3600 - t.rem_euclid(3600) + 300) as u64));
    }
}
