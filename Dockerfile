# Streamlit dashboard image. It reads pre-computed artifacts from data/processed
# (produced by `ccip all` locally or Databricks notebook 05), mounted at runtime:
#   docker build -t ccip-dashboard .
#   docker run -p 8501:8501 -v "$PWD/data/processed:/app/data/processed:ro" ccip-dashboard
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements-dashboard.txt .
RUN pip install -r requirements-dashboard.txt

COPY src/ src/
COPY dashboard/ dashboard/

RUN useradd --create-home --uid 10001 app && mkdir -p data/processed && chown -R app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
