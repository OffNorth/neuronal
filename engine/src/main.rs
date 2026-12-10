//! neuronal [--once] [--model chemin] [--state chemin]
//! Tourne en continu (chaque heure, 1 min 30 après la clôture de la bougie) ou un seul passage avec --once.
//! Telegram (facultatif) : variables d'environnement TELEGRAM_TOKEN et TELEGRAM_CHAT_ID.
use neuronal::{http, live, markets::MARKETS, net::Model, paper};
use std::time::{SystemTime, UNIX_EPOCH};

fn now() -> i64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 }

fn tg(text: &str) {
    println!("{text}");
    let (Ok(tok), Ok(chat)) = (std::env::var("TELEGRAM_TOKEN"), std::env::var("TELEGRAM_CHAT_ID")) else { return };
    let url = format!("https://api.telegram.org/bot{tok}/sendMessage");
    if let Err(e) = http::post_form(&url, &[("chat_id", &chat), ("text", text), ("parse_mode", "HTML"), ("disable_web_page_preview", "true")]) {
        eprintln!("Telegram indisponible : {e}");
    }
}

fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()).unwrap_or_else(|| default.to_string())
}

fn main() {
    let once = std::env::args().any(|a| a == "--once");
    let model_path = arg("--model", "models/neuronal-weights.json");
    let state_path = arg("--state", "state/paper.json");
    let model = match Model::load(&model_path) {
        Ok(m) => m,
        Err(e) => { eprintln!("modèle introuvable ({e}) : lancer d'abord python3 -m neuronal.train"); std::process::exit(1) }
    };
    let s = paper::Settings::from_env();
    tg(&format!("🤖 IA neuronale démarrée (paper, Rust) · modèle du {} · seuil {} · {} marchés", model.date, model.threshold, MARKETS.len()));
    loop {
        let t = now();
        let bars = live::recent(t);
        let mut st = paper::load(&state_path, &s, t);
        let (msgs, preds) = paper::step(&mut st, &bars, &model, &s, now());
        if !preds.is_empty() { println!("prévisions : {}", preds.join(", ")); }
        if let Err(e) = paper::save(&state_path, &st) { eprintln!("état non enregistré : {e}"); }
        if !msgs.is_empty() { tg(&format!("🤖 <b>IA neuronale</b>\n{}", msgs.join("\n"))); }
        if once { break; }
        let t = now();
        std::thread::sleep(std::time::Duration::from_secs((3600 - t.rem_euclid(3600) + 90) as u64));
    }
}
