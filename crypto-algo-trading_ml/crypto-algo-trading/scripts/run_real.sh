#!/usr/bin/env bash
# ONE COMMAND to produce REAL-market results (needs internet):
#
#     make real          # all 40 symbols, history from START_MONTH (default 2021-01), 15 tuning trials
#     make real-quick    # 15 symbols, history from 2022-01, 8 trials  -> a good first run, much faster
#
# What it does: preflight network check -> download (Binance bulk + REST, funding, Fear&Greed) -> features ->
# walk-forward training -> simulation -> deep EDA -> extended analytics -> RESULTS.md (+ README results block)
# -> re-executes the notebooks on the real data -> latest signals.
# Everything lands in reports/ (small CSV/PNG files, safe to commit). Raw data stays in data/ (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
[ -f .venv/bin/activate ] && . .venv/bin/activate
PY=${PY:-python}
N_SYMBOLS=${N_SYMBOLS:-}
N_TRIALS=${N_TRIALS:-15}
export START_MONTH=${START_MONTH:-2021-01}
export REPORT_DIR=${REPORT_DIR:-$PWD/reports}

echo "== 0/6 preflight (network + data folder)"
$PY - <<'PY'
import os, sys, requests
from pathlib import Path
checks = {
    "Binance bulk files": "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2023-01.zip",
    "Binance spot REST": os.getenv("BINANCE_API_BASE", "https://api.binance.com").rstrip("/") + "/api/v3/ping",
    "Binance futures REST (funding)": os.getenv("BINANCE_FAPI_BASE", "https://fapi.binance.com").rstrip("/") + "/fapi/v1/ping",
    "alternative.me Fear&Greed": "https://api.alternative.me/fng/?limit=1",
}
ok = {}
for name, url in checks.items():
    try:
        r = requests.head(url, timeout=20, allow_redirects=True) if "zip" in url else requests.get(url, timeout=20)
        ok[name] = r.status_code < 400
        print(f"  {'OK  ' if ok[name] else 'FAIL'} {name}  (HTTP {r.status_code})")
    except Exception as e:
        ok[name] = False
        print(f"  FAIL {name}  ({type(e).__name__})")
if not ok["Binance bulk files"]:
    sys.exit("Cannot reach data.binance.vision - this is where the history comes from. Check your internet/proxy.")
if not ok["Binance spot REST"]:
    print("  note: spot REST unreachable -> the newest days (current month) will be missing. If you got HTTP 451, set\n"
          "        BINANCE_API_BASE=https://data-api.binance.vision in .env and retry.")
if not ok["Binance futures REST (funding)"]:
    print("  note: funding rates unavailable -> funding features become 0 (the pipeline still runs).")
if not ok["alternative.me Fear&Greed"]:
    print("  note: Fear&Greed unavailable -> fng features default to 50 (neutral).")
sys.path.insert(0, ".")
from src import config as C
if C.data_source() == "synthetic":
    sys.exit(f"{C.DATA_DIR} contains SYNTHETIC demo data. Use a clean folder:  DATA_DIR=./data_real make real")
PY

echo "== 1-5/6 download -> features -> train -> simulate -> eda -> analyze -> results"
$PY -m src.pipeline full --source api --n-trials "$N_TRIALS" ${N_SYMBOLS:+--n-symbols "$N_SYMBOLS"}

echo "== 6/6 re-execute notebooks on the real data"
$PY scripts/run_notebooks.py

echo
echo "DONE. Open reports/RESULTS.md (also pasted into README.md between the RESULTS markers)."
echo "Next: read the verdict flags, write your own 3-5 sentence interpretation in README.md, commit reports/ and notebooks/."
