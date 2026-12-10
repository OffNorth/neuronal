//! Marchés suivis — même ordre et mêmes frais que neuronal/markets.py (l'ordre donne le numéro du marché pour le réseau).
pub struct Market { pub id: &'static str, pub src: &'static str, pub sym: &'static str, pub live_sym: &'static str, pub cost: f64 }
pub const MARKETS: &[Market] = &[
    Market { id: "btc", src: "binance", sym: "BTCUSDT", live_sym: "BTCUSDT", cost: 0.0010 },
    Market { id: "eth", src: "binance", sym: "ETHUSDT", live_sym: "ETHUSDT", cost: 0.0010 },
    Market { id: "sol", src: "binance", sym: "SOLUSDT", live_sym: "SOLUSDT", cost: 0.0012 },
    Market { id: "bnb", src: "binance", sym: "BNBUSDT", live_sym: "BNBUSDT", cost: 0.0012 },
    Market { id: "xrp", src: "binance", sym: "XRPUSDT", live_sym: "XRPUSDT", cost: 0.0012 },
    Market { id: "nas100", src: "dukascopy", sym: "USATECHIDXUSD", live_sym: "NQ=F", cost: 0.0003 },
    Market { id: "spx", src: "dukascopy", sym: "USA500IDXUSD", live_sym: "ES=F", cost: 0.0003 },
    Market { id: "dow", src: "dukascopy", sym: "USA30IDXUSD", live_sym: "YM=F", cost: 0.0003 },
    Market { id: "gold", src: "dukascopy", sym: "XAUUSD", live_sym: "GC=F", cost: 0.0004 },
    Market { id: "silver", src: "dukascopy", sym: "XAGUSD", live_sym: "SI=F", cost: 0.0008 },
    Market { id: "oil", src: "dukascopy", sym: "LIGHTCMDUSD", live_sym: "CL=F", cost: 0.0008 },
    Market { id: "eurusd", src: "dukascopy", sym: "EURUSD", live_sym: "EURUSD=X", cost: 0.0002 },
];
pub fn duka_div(sym: &str) -> f64 { if sym == "EURUSD" { 100000.0 } else { 1000.0 } }
pub fn index_of(id: &str) -> Option<usize> { MARKETS.iter().position(|m| m.id == id) }
