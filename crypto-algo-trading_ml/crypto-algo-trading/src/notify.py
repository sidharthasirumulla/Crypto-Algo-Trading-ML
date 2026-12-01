"""Telegram notifications (set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID). No-ops if not configured."""
from __future__ import annotations

import logging

import pandas as pd
import requests

from . import config as C

log = logging.getLogger(__name__)


def send_telegram(text: str) -> bool:
    if not (C.TELEGRAM_TOKEN and C.TELEGRAM_CHAT_ID):
        log.info("telegram not configured; message:\n%s", text)
        return False
    r = requests.post(f"https://api.telegram.org/bot{C.TELEGRAM_TOKEN}/sendMessage",
                      json={"chat_id": C.TELEGRAM_CHAT_ID, "text": text}, timeout=15)
    return r.ok


def format_signals(sig: pd.DataFrame) -> str:
    buys = sig[sig["signal"]]
    head = f"Signals for bar {sig['ts'].iloc[0]:%Y-%m-%d %H:%M} UTC (enter next hour, hold ~{C.HORIZON_H}h)"
    if buys.empty:
        return head + "\nNo trades: nothing above the probability threshold."
    lines = [f"{r.symbol}: P(up>{C.TARGET_THRESHOLD:.0%})={r.proba_ens:.2f} @ {r.close:g}" for r in buys.itertuples()]
    return head + "\n" + "\n".join(lines) + f"\nStop {C.STOP_LOSS:.0%} / target {C.TAKE_PROFIT:.0%}"


def notify_signals(sig: pd.DataFrame) -> bool:
    return send_telegram(format_signals(sig))
