FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REVIEWLENS_ENV=production \
    PORT=8000

WORKDIR /app

# Install pinned production runtime dependencies first for layer caching
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy backend, ML package, and processed dataset splits
COPY api/ ./api/
COPY ml/ ./ml/
COPY data/processed/ ./data/processed/
COPY models/ ./models/

# Pre-cache NLTK corpora inside image so inference never downloads over the network
RUN python -m ml.config

# Because models/*.joblib is gitignored in source checkouts, train baseline bundle if absent
RUN if [ ! -f models/model.joblib ] && [ -f data/processed/train.csv ] && [ -f data/processed/val.csv ]; then \
      python -m ml.train; \
    fi

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/ready', timeout=3)" || exit 1

# Single worker keeps RSS inside 512 MB low-cost container limits (~260 MB traced peak)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
