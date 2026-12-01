FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 DATA_DIR=/app/data REPORT_DIR=/app/reports
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY dashboard ./dashboard
COPY notebooks ./notebooks
# default: one full incremental cycle (download -> features -> predict [-> train if no model yet])
# mount /app/data and /app/reports as volumes so runs are incremental
CMD ["python", "-m", "src.pipeline", "all", "--source", "api", "--notify"]
