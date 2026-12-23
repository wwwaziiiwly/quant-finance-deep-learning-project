"""Fixed market-cost scenarios, not a reconstruction of every historical fee."""

INITIAL_ACCOUNT = 10_000_000.0

EXECUTION_BY_DATASET = {
    # A-share: 5 bps assumed commission on both sides plus 5 bps current
    # sell-side stamp duty; standard 100-share lot and RMB 5 minimum commission.
    "cn_daily": {
        "market": "A股",
        "open_cost": 0.0005,
        "close_cost": 0.0010,
        "min_cost": 5.0,
        "trade_unit": 100,
        "limit_threshold": None,
        "currency": "CNY",
    },
    "cn_hourly": {
        "market": "A股",
        "open_cost": 0.0005,
        "close_cost": 0.0010,
        "min_cost": 5.0,
        "trade_unit": 100,
        "limit_threshold": None,
        "currency": "CNY",
    },
    # US equities: a conservative 5 bps all-in one-way trading-friction
    # assumption (commission, spread and open-price slippage); whole shares.
    "us_daily": {
        "market": "美股",
        "open_cost": 0.0005,
        "close_cost": 0.0005,
        "min_cost": 0.0,
        "trade_unit": 1,
        "limit_threshold": None,
        "currency": "USD",
    },
    "us_hourly": {
        "market": "美股",
        "open_cost": 0.0005,
        "close_cost": 0.0005,
        "min_cost": 0.0,
        "trade_unit": 1,
        "limit_threshold": None,
        "currency": "USD",
    },
    # Binance spot: standard-user 10 bps maker/taker fee approximation;
    # crypto assets can be held fractionally.
    "crypto_daily": {
        "market": "Binance现货",
        "open_cost": 0.0010,
        "close_cost": 0.0010,
        "min_cost": 0.0,
        "trade_unit": None,
        "limit_threshold": None,
        "currency": "USDT",
    },
    "crypto_4h": {
        "market": "Binance现货",
        "open_cost": 0.0010,
        "close_cost": 0.0010,
        "min_cost": 0.0,
        "trade_unit": None,
        "limit_threshold": None,
        "currency": "USDT",
    },
}
