PY ?= python
.PHONY: install data features train simulate predict all test dashboard demo docker-build docker-run eda analyze results notebooks real real-quick demo-full

install:        ## create env + install deps
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
data:           ## incremental download of raw data (Binance, funding, Fear&Greed)
	$(PY) -m src.pipeline download --source api
features:       ## combine + transform (incremental)
	$(PY) -m src.pipeline features
train:          ## walk-forward training + tuning + final models
	$(PY) -m src.pipeline train
simulate:       ## vector + exact simulations, reports, plots
	$(PY) -m src.pipeline simulate
predict:        ## latest trades from the newest bar
	$(PY) -m src.pipeline predict
eda:            ## deep EDA tables + figures -> reports/eda/
	$(PY) -m src.pipeline eda
analyze:        ## extended metrics, benchmark tests, permutation test, cost sensitivity
	$(PY) -m src.pipeline analyze
results:        ## RESULTS.md + README results block from reports/
	$(PY) -m src.pipeline results
notebooks:      ## execute all notebooks and store their outputs
	$(PY) scripts/run_notebooks.py
real:           ## REAL data, full universe: download -> ... -> results -> notebooks (needs internet)
	bash scripts/run_real.sh
real-quick:     ## REAL data, 15 symbols from 2022-01, 8 tuning trials (good first run)
	N_SYMBOLS=15 START_MONTH=2022-01 N_TRIALS=8 bash scripts/run_real.sh
demo-full:      ## SYNTHETIC end-to-end incl. eda/analyze/results into /tmp (code check only)
	DATA_DIR=/tmp/demo_data REPORT_DIR=/tmp/demo_reports $(PY) -m src.pipeline full --source synthetic --n-symbols 8 --n-trials 3
all:            ## what cron runs
	$(PY) -m src.pipeline all --source api
demo:           ## offline smoke test on SYNTHETIC data (not real results)
	DATA_DIR=/tmp/demo_data REPORT_DIR=/tmp/demo_reports $(PY) -m src.pipeline all --source synthetic --n-symbols 8 --n-trials 3
test:
	$(PY) -m pytest -q tests
dashboard:
	streamlit run dashboard/app.py
docker-build:
	docker build -t crypto-algo .
docker-run:
	docker run --rm --env-file .env -v $(PWD)/data:/app/data -v $(PWD)/reports:/app/reports crypto-algo
