"""Offline tests for the download / join code.

The sandbox this project was built in has no internet, so the live Binance / alternative.me endpoints
cannot be called. These tests replace the HTTP layer (``data_loader._get``) with fake responses that use the
documented payload formats (headerless bulk CSV in a zip, REST kline arrays, funding JSON, Fear & Greed JSON,
millisecond AND microsecond timestamps). They verify parsing, paging, incremental updates and the as-of joins.
They do NOT prove the live endpoints still behave as documented - run `make data` once on a real machine.
"""
import io
import json
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src import config as C
from src import data_loader as D
from src import store
from src.features import build_features, update_features

HOUR = 3_600_000


class FakeResp:
    def __init__(self, status=200, content=b"", payload=None):
        self.status_code, self.content, self._payload = status, content, payload

    def json(self):
        return self._payload


def kline_row(open_ms, price, scale=1):
    """One Binance kline row (12 fields). ``scale`` = 1000 turns ms into the 2025+ microsecond format."""
    o = open_ms * scale
    return [o, f"{price:.4f}", f"{price * 1.01:.4f}", f"{price * 0.99:.4f}", f"{price * 1.002:.4f}", "10.5",
            o + HOUR * scale - 1, "1050.0", 321, "5.1", "510.0", "0"]


def bulk_zip(rows) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("X.csv", "\n".join(",".join(map(str, r)) for r in rows))   # NO header, like the real files
    return buf.getvalue()


class _Dirs:
    """Redirect RAW/PROC/MODEL/REPORT dirs to a temp folder for the duration of a test."""
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.patches = [mock.patch.object(C, n, root / n.lower()) for n in ("RAW_DIR", "PROC_DIR", "MODEL_DIR", "REPORT_DIR")]
        for p in self.patches:
            p.start()
        for n in ("raw", "proc_dir", "model_dir", "report_dir"):
            (root / n).mkdir(exist_ok=True)
        return root

    def __exit__(self, *a):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()


def test_bulk_zip_millisecond_and_microsecond_timestamps_agree():
    t0 = int(pd.Timestamp("2024-03-01").timestamp() * 1000)
    ms = [kline_row(t0 + i * HOUR, 100 + i) for i in range(5)]
    us = [kline_row(t0 + i * HOUR, 100 + i, scale=1000) for i in range(5)]
    with mock.patch.object(D, "_get", side_effect=[FakeResp(content=bulk_zip(ms)), FakeResp(content=bulk_zip(us))]):
        a = D.download_month("BTCUSDT", "2024-03")
        b = D.download_month("BTCUSDT", "2025-03")
    assert list(a["ts"]) == list(pd.date_range("2024-03-01", periods=5, freq="h"))
    assert list(b["ts"]) == list(a["ts"])                       # microsecond file parses to the same instants
    assert str(a["ts"].dtype) == "datetime64[ns]"
    assert set(D.KEEP) == set(a.columns) and a["close"].iloc[0] > 0


def test_missing_month_returns_none():
    with mock.patch.object(D, "_get", return_value=FakeResp(status=404)):
        assert D.download_month("DELISTEDUSDT", "2023-01") is None


def test_rest_klines_paging_and_forming_candle_is_dropped():
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    start = now - pd.Timedelta(hours=1500)
    s_ms = int(start.timestamp() * 1000)
    page1 = [kline_row(s_ms + i * HOUR, 100 + i) for i in range(1000)]
    # second page ends with the bar that opened THIS hour (still forming) -> must be excluded
    page2 = [kline_row(s_ms + (1000 + i) * HOUR, 100) for i in range(501)]
    with mock.patch.object(D, "_get", side_effect=[FakeResp(payload=page1), FakeResp(payload=page2)]), \
            mock.patch.object(D.time, "sleep"):
        df = D.fetch_rest_klines("ETHUSDT", s_ms)
    assert len(df) == 1500                                       # 1501 fetched, forming candle removed
    assert df["ts"].is_monotonic_increasing and df["ts"].is_unique
    assert df["ts"].max() == now - pd.Timedelta(hours=1)


def test_update_symbol_is_incremental():
    with _Dirs():
        s0 = pd.Timestamp("2025-01-01")
        first = [kline_row(int((s0 + pd.Timedelta(hours=i)).timestamp() * 1000), 100 + i) for i in range(48)]
        fake_month = D._clean_klines(pd.DataFrame(first, columns=D.KLINE_COLS))
        with mock.patch.object(D, "download_month", return_value=fake_month), \
                mock.patch.object(D, "month_list", return_value=["2025-01"]), \
                mock.patch.object(D, "fetch_rest_klines", return_value=pd.DataFrame(columns=D.KEEP)):
            d1 = D.update_symbol("BTCUSDT")
        assert len(d1) == 48
        tail = D._clean_klines(pd.DataFrame(
            [kline_row(int((s0 + pd.Timedelta(hours=i)).timestamp() * 1000), 100 + i) for i in range(46, 60)],
            columns=D.KLINE_COLS))                               # overlaps the last 2 stored bars on purpose
        with mock.patch.object(D, "fetch_rest_klines", return_value=tail) as f, \
                mock.patch.object(D, "download_month") as dm:
            d2 = D.update_symbol("BTCUSDT")
        dm.assert_not_called()                                   # second run never re-downloads history
        asked = f.call_args[0][1]
        assert asked == int((d1["ts"].max() + pd.Timedelta(hours=1)).timestamp() * 1000)
        assert len(d2) == 60 and d2["ts"].is_unique              # overlap de-duplicated


def test_funding_and_fear_greed_parse():
    with _Dirs():
        f0 = int(pd.Timestamp("2024-01-01 08:00:00.123").timestamp() * 1000)
        rows = [{"symbol": "BTCUSDT", "fundingTime": f0 + i * 8 * HOUR, "fundingRate": "0.00010000", "markPrice": "1"}
                for i in range(6)]
        with mock.patch.object(D, "_get", return_value=FakeResp(payload=rows)):
            f = D.update_funding("BTCUSDT")
        assert len(f) == 6 and (f["ts"].dt.minute == 0).all() and f["funding_rate"].iloc[0] == 1e-4
        day = int(pd.Timestamp("2024-01-01").timestamp())
        payload = {"data": [{"value": str(30 + i), "timestamp": str(day + i * 86400), "value_classification": "x"}
                            for i in range(5)][::-1]}            # the API returns newest first
        with mock.patch.object(D, "_get", return_value=FakeResp(payload=payload)):
            g = D.update_fear_greed()
        assert g["ts"].is_monotonic_increasing and g["fng"].iloc[0] == 30.0


def _write_raw(sym, ts, price0):
    rng = np.random.default_rng(abs(hash(sym)) % 2**32)
    close = price0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(ts))))
    o = np.r_[close[0], close[:-1]]
    qv = rng.lognormal(13, 0.3, len(ts))
    store.write(pd.DataFrame({"ts": ts, "open": o, "high": np.maximum(o, close) * 1.002, "low": np.minimum(o, close) * .998,
                              "close": close, "volume": qv / close, "quote_volume": qv, "trades": (qv / 50).astype(int),
                              "taker_buy_quote": qv * .5}), store.path(C.RAW_DIR / "klines", sym))


def test_load_panel_asof_joins_do_not_look_ahead():
    with _Dirs():
        ts = pd.date_range("2024-01-01", periods=72, freq="h")
        _write_raw("BTCUSDT", ts, 100)
        store.write(pd.DataFrame({"ts": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 08:00", "2024-01-01 16:00"]),
                                  "funding_rate": [0.001, 0.002, 0.003]}), store.path(C.RAW_DIR / "funding", "BTCUSDT"))
        store.write(pd.DataFrame({"ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "fng": [10., 20., 30.]}),
                    store.path(C.RAW_DIR, "fear_greed"))
        p = D.load_panel().set_index("ts")
        assert p.loc["2024-01-01 07:00", "funding_rate"] == 0.001     # 08:00 value not visible at 07:00
        assert p.loc["2024-01-01 08:00", "funding_rate"] == 0.002
        # F&G stamped 2024-01-01 is only known at the END of that day
        assert np.isnan(p.loc["2024-01-01 12:00", "fng"])
        assert p.loc["2024-01-02 00:00", "fng"] == 10.0
        assert p.loc["2024-01-03 00:00", "fng"] == 20.0


def test_incremental_features_equal_full_recompute():
    with _Dirs():
        ts_full = pd.date_range("2024-01-01", periods=2200, freq="h")
        syms = ["BTCUSDT", "ETHUSDT", "ADAUSDT"]
        for s in syms:                                            # stage 1: only the first 1900 bars exist
            _write_raw(s, ts_full, 100)
        full_raw = {s: store.read(store.path(C.RAW_DIR / "klines", s)) for s in syms}
        for s in syms:
            store.write(full_raw[s].iloc[:1900], store.path(C.RAW_DIR / "klines", s))
        update_features(lambda since: D.load_panel(since))
        for s in syms:                                            # stage 2: new bars arrive
            store.write(full_raw[s], store.path(C.RAW_DIR / "klines", s))
        inc = update_features(lambda since: D.load_panel(since))
        full = build_features(D.load_panel())
        a = inc.set_index(["ts", "symbol"]).sort_index()
        b = full.set_index(["ts", "symbol"]).sort_index()
        assert a.index.equals(b.index)
        num = a.select_dtypes("number").columns
        assert float(np.nanmax(np.abs(a[num].values - b[num].values))) < 1e-8
