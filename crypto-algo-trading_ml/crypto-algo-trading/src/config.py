"""Central configuration. Everything tunable lives here (or in env vars)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Data NEVER goes to git. Point DATA_DIR at a mounted drive / bucket if you like.
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODEL_DIR = Path(os.getenv("MODEL_DIR", DATA_DIR / "models"))
REPORT_DIR = Path(os.getenv("REPORT_DIR", ROOT / "reports"))
for _d in (RAW_DIR, PROC_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- universe
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT", "DOGEUSDT",
    "TRXUSDT", "LTCUSDT", "LINKUSDT", "DOTUSDT", "AVAXUSDT", "MATICUSDT", "ATOMUSDT",
    "UNIUSDT", "ETCUSDT", "XLMUSDT", "BCHUSDT", "NEARUSDT", "FILUSDT", "ALGOUSDT",
    "VETUSDT", "ICPUSDT", "AAVEUSDT", "EOSUSDT", "XTZUSDT", "THETAUSDT", "SANDUSDT",
    "MANAUSDT", "AXSUSDT", "FTMUSDT", "GRTUSDT", "CHZUSDT", "ENJUSDT", "CRVUSDT",
    "COMPUSDT", "SNXUSDT", "SUSHIUSDT", "1INCHUSDT", "ZECUSDT",
]
MARKET_SYMBOL = "BTCUSDT"          # used as the market factor
INTERVAL = "1h"
START_MONTH = os.getenv("START_MONTH", "2021-01")   # bulk history start (YYYY-MM)

# ---------------------------------------------------------------- target
HORIZON_H = 24                       # predict return over the next 24 hours
TARGET_THRESHOLD = 0.01              # "up" = forward return > +1%
TO_PREDICT = "target_up"             # classification target
TO_PREDICT_REG = "future_ret"        # regression target

# ---------------------------------------------------------------- features
LOOKBACK_H = 800                     # history needed to compute any feature
RECOMPUTE_MARGIN_H = HORIZON_H + 48  # rows this close to the end get recomputed incrementally

# ---------------------------------------------------------------- modelling
TRAIN_STRIDE = 3                     # use every 3rd hour for training (rows overlap heavily)
N_SPLITS = 6                         # walk-forward test windows
TEST_DAYS = 90                       # each test window length
MIN_TRAIN_DAYS = 365
GAP_H = HORIZON_H                    # purge gap between train and test (no label leakage)
SEED = 42

# ---------------------------------------------------------------- trading
FEE = 0.001                          # 0.10% per side (Binance spot taker)
SLIPPAGE = 0.0005                    # 0.05% per side
COST = FEE + SLIPPAGE
INITIAL_CAPITAL = 10_000.0
PROB_THRESHOLD = 0.55
MAX_POSITIONS = 5
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06
HOURS_PER_YEAR = 24 * 365

# ---------------------------------------------------------------- notifications / broker (env only)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
BINANCE_TESTNET_KEY = os.getenv("BINANCE_TESTNET_KEY")
BINANCE_TESTNET_SECRET = os.getenv("BINANCE_TESTNET_SECRET")


# ---------------------------------------------------------------- data provenance
# Every run records WHERE its data came from, so notebooks / reports can never silently present
# synthetic smoke-test numbers as real market results.
def set_data_source(kind: str) -> None:
    """kind: 'real' (Binance/alternative.me download) or 'synthetic' (offline generator)."""
    (PROC_DIR / "data_source.json").write_text(json.dumps({"data_source": kind}))


def data_source() -> str:
    p = PROC_DIR / "data_source.json"
    try:
        return json.loads(p.read_text()).get("data_source", "unknown")
    except (OSError, ValueError):
        return "unknown"
