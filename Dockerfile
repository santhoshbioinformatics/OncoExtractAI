FROM python:3.13-slim-bookworm

ARG APP_UID=10001
ARG APP_GID=10001

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-osd \
    && rm -rf /var/lib/apt/lists/* \
    && test "$APP_UID" -gt 0 \
    && test "$APP_GID" -gt 0 \
    && groupadd --non-unique --gid "$APP_GID" oncoextract \
    && useradd --non-unique --uid "$APP_UID" --gid "$APP_GID" --create-home \
        --no-log-init --shell /usr/sbin/nologin oncoextract \
    && install -d -m 0700 -o "$APP_UID" -g "$APP_GID" /work

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    ONCOEXTRACT_WORK_ROOT=/work

WORKDIR /app
COPY requirements-reviewer.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-reviewer.txt \
    && python -m pip check

COPY src/oncoextract/ ./src/oncoextract/
COPY LICENSE.md ./
COPY review_dataset.py ./
COPY apps/__init__.py ./apps/
COPY apps/review_app/ ./apps/review_app/
COPY .streamlit/config.toml ./.streamlit/config.toml

USER oncoextract
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read().strip() == b'ok'"]

CMD ["python", "-m", "streamlit", "run", "review_dataset.py", "--server.headless=true", "--server.address=0.0.0.0", "--server.port=8501", "--server.fileWatcherType=none", "--client.showErrorDetails=none"]
