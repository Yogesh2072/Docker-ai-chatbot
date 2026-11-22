# One image for the API server, the RQ worker and the ingest job.
# docker-compose.yml picks which one to run via `command:`.
FROM python:3.11-slim

# Don't write .pyc files, and print logs immediately (no buffering)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy the application code (see .dockerignore for what is left out)
COPY . .

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8001

# Default: the API server. The worker and ingest services override this.
CMD ["python", "-m", "rag_queue.main"]
