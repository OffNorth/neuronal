//! Requêtes HTTP (certificats du système, proxy des variables d'environnement), avec nouvelles tentatives.
use std::time::Duration;
use ureq::tls::{RootCerts, TlsConfig};

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build()
        .into()
}

/// Ok(Some(corps)), Ok(None) si 404 (n'existe pas), Err après `tries` échecs.
pub fn fetch(url: &str, tries: u32) -> Result<Option<Vec<u8>>, ()> {
    let a = agent();
    for k in 0..tries {
        match a.get(url).header("User-Agent", "Mozilla/5.0").call() {
            Ok(mut r) if r.status() == 200 => {
                if let Ok(b) = r.body_mut().with_config().limit(50_000_000).read_to_vec() { return Ok(Some(b)); }
            }
            Ok(r) if r.status() == 404 => return Ok(None),
            Ok(r) if r.status() == 429 => { // trop de requêtes : attendre plus longtemps (Dukascopy)
                std::thread::sleep(Duration::from_secs(30 * (k as u64 + 1)));
                continue;
            }
            _ => {}
        }
        std::thread::sleep(Duration::from_secs(2 * (k as u64 + 1)));
    }
    Err(())
}

/// Corps de la réponse, None si 404 ou après `tries` échecs.
pub fn get(url: &str, tries: u32) -> Option<Vec<u8>> { fetch(url, tries).ok().flatten() }

pub fn post_form(url: &str, form: &[(&str, &str)]) -> Result<(), String> {
    let r = agent().post(url).send_form(form.iter().copied()).map_err(|e| e.to_string())?;
    if r.status() == 200 { Ok(()) } else { Err(format!("HTTP {}", r.status())) }
}
