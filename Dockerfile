# Container image for hosts that run Docker (Render, Railway, Fly.io, a VPS, Hugging Face Docker Spaces ...).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    DATA_DIR=/data \
    HF_HOME=/data/hf-cache \
    EMBEDDING_BACKEND=auto

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN mkdir -p /data && useradd -m appuser && chown -R appuser /app /data
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl --fail http://localhost:${PORT:-8501}/_stcore/health || exit 1

# Hosts such as Render inject $PORT; default to 8501 locally.
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
