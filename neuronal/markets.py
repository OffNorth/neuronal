"""Marchés suivis : crypto (Binance, 24 h/24) et indices / or / argent / pétrole / euro (Dukascopy pour l'historique, en UTC).
cost = frais aller-retour estimés (écart achat-vente + commission), en fraction du prix."""
MARKETS = {
    # id : (source historique, symbole historique, source en direct, symbole en direct, frais aller-retour)
    'btc':     ('binance', 'BTCUSDT', 'binance', 'BTCUSDT', 0.0010),
    'eth':     ('binance', 'ETHUSDT', 'binance', 'ETHUSDT', 0.0010),
    'sol':     ('binance', 'SOLUSDT', 'binance', 'SOLUSDT', 0.0012),
    'bnb':     ('binance', 'BNBUSDT', 'binance', 'BNBUSDT', 0.0012),
    'xrp':     ('binance', 'XRPUSDT', 'binance', 'XRPUSDT', 0.0012),
    'nas100':  ('dukascopy', 'USATECHIDXUSD', 'yahoo', 'NQ=F', 0.0003),
    'spx':     ('dukascopy', 'USA500IDXUSD', 'yahoo', 'ES=F', 0.0003),
    'dow':     ('dukascopy', 'USA30IDXUSD', 'yahoo', 'YM=F', 0.0003),
    'gold':    ('dukascopy', 'XAUUSD', 'yahoo', 'GC=F', 0.0004),
    'silver':  ('dukascopy', 'XAGUSD', 'yahoo', 'SI=F', 0.0008),
    'oil':     ('dukascopy', 'LIGHTCMDUSD', 'yahoo', 'CL=F', 0.0008),
    'eurusd':  ('dukascopy', 'EURUSD', 'yahoo', 'EURUSD=X', 0.0002),
}
CRYPTO = [k for k, v in MARKETS.items() if v[0] == 'binance']
DUKA_DIV = {'EURUSD': 100000}  # prix Dukascopy en entiers ÷ 1000 (÷ 100000 pour les paires de devises)
