# Deployment notes (cloud)

The code is container-ready; these recipes were **not** executed from the authoring environment (no cloud access),
so treat them as a starting point and verify on your account.

## Option A - small VM + cron (simplest)
1. Create a small VM (1 vCPU / 2 GB is enough for hourly inference; training is heavier - run it weekly or on a bigger box).
2. `git clone` the repo, `make install`, copy `.env.example` to `.env`, fill in secrets.
3. Put `DATA_DIR` on a persistent disk.
4. Add the two crontab lines from `cron/run_daily.sh` (hourly run, weekly `--retrain`).
5. Dashboard: `streamlit run dashboard/app.py --server.port 8501` behind a reverse proxy (or `docker run -p 8501:8501 ... streamlit ...`).

## Option B - container job on a serverless platform (e.g. Google Cloud Run Jobs)
1. `docker build -t REGION-docker.pkg.dev/PROJECT/repo/crypto-algo .` and push.
2. Create a Job from the image; mount a Cloud Storage bucket (or a volume) at `/app/data` and `/app/reports`
   so incremental state survives between runs.
3. Store `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` in Secret Manager and expose as env vars.
4. Schedule the job hourly with Cloud Scheduler (`5 * * * *`). Run a second job weekly with `--retrain`.
5. Deploy the dashboard as a Cloud Run *service* from the same image with command
   `streamlit run dashboard/app.py --server.port 8080 --server.address 0.0.0.0` and the same bucket mounted read-only.
