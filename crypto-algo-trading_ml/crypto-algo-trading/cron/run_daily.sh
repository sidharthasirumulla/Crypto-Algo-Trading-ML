#!/usr/bin/env bash
# Hourly signal run. Binance bars close on the hour, so run a few minutes later.
#
#   crontab -e
#   5 * * * *  /path/to/crypto-algo-trading/cron/run_daily.sh            >> /var/log/crypto-algo.log 2>&1
#   0 3 * * 0  /path/to/crypto-algo-trading/cron/run_daily.sh --retrain  >> /var/log/crypto-algo.log 2>&1   # weekly retrain
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
[ -f .venv/bin/activate ] && . .venv/bin/activate
exec 9>/tmp/crypto-algo.lock
flock -n 9 || { echo "$(date -u) previous run still active, skipping"; exit 0; }   # never overlap runs
echo "=== $(date -u +%FT%TZ) run start"
python -m src.pipeline all --source api --notify "$@"
echo "=== $(date -u +%FT%TZ) run done"
