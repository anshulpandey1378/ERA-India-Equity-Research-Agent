FROM python:3.11-slim

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin era

WORKDIR /home/era/app

# Chromium prints the canonical Professional HTML report to the matching PDF.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        chromium \
        fonts-dejavu-core \
        fonts-liberation \
        libfreetype6 \
        libfontconfig1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    apt-get purge -y --auto-remove build-essential && \
    rm -rf /var/lib/apt/lists/*

# Copy source code with the runtime user's ownership.
COPY --chown=era:era . .

RUN mkdir -p era_equity/core/output era_equity/logs era_equity/web_app/data && \
    chown era:era era_equity/core/output era_equity/logs era_equity/web_app/data

USER era

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/era \
    ERA_CHROME_PATH=/usr/bin/chromium \
    PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn era_equity.web_app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
