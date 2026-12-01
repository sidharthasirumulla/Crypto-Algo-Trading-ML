"""Optional order placement on the Binance SPOT *testnet* (https://testnet.binance.vision).

Safe by default: ``dry_run=True`` only prints what would be sent. Keys come from
BINANCE_TESTNET_KEY / BINANCE_TESTNET_SECRET. Long-only (spot). Nothing here is financial advice;
do not point BASE at the live exchange unless you fully understand the risks.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import time
from urllib.parse import urlencode

import pandas as pd
import requests

from . import config as C

log = logging.getLogger(__name__)
BASE = "https://testnet.binance.vision"


def _signed(method: str, path: str, params: dict) -> requests.Response:
    params = {**params, "timestamp": int(time.time() * 1000), "recvWindow": 5000}
    q = urlencode(params)
    sig = hmac.new(C.BINANCE_TESTNET_SECRET.encode(), q.encode(), hashlib.sha256).hexdigest()
    return requests.request(method, f"{BASE}{path}?{q}&signature={sig}",
                            headers={"X-MBX-APIKEY": C.BINANCE_TESTNET_KEY}, timeout=15)


def buy_market(symbol: str, usdt: float, dry_run: bool = True):
    if dry_run:
        log.info("[dry-run] BUY %s for %.2f USDT", symbol, usdt)
        return {"dry_run": True, "symbol": symbol, "quoteOrderQty": usdt}
    if not (C.BINANCE_TESTNET_KEY and C.BINANCE_TESTNET_SECRET):
        raise RuntimeError("set BINANCE_TESTNET_KEY / BINANCE_TESTNET_SECRET")
    r = _signed("POST", "/api/v3/order", {"symbol": symbol, "side": "BUY", "type": "MARKET", "quoteOrderQty": usdt})
    r.raise_for_status()
    return r.json()


def execute_signals(sig: pd.DataFrame, usdt_per_trade: float = 100.0, dry_run: bool = True) -> list:
    """Place one market buy per signal. Exits (stop / target / 24h) are NOT automated here."""
    return [buy_market(s, usdt_per_trade, dry_run) for s in sig.loc[sig["signal"], "symbol"]]
